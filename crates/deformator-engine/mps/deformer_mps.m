#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// C ABI structs shared with crates/deformator-engine/src/mps.rs
// ============================================================================

typedef struct {
    const char *name;
    const void *data;
    size_t byte_len;
    int dtype; // 0 = f32, 1 = f16, 2 = bf16
    int ndim;
    int64_t shape[5];
} MpsWeightEntry;

typedef void (*MpsStageCallback)(
    void *user_data,
    int stage_kind, // 1=Encoder, 2=DeMix, 3=DecodeSlot
    int a,
    int b,
    int c,
    int d
);

static inline MPSDataType to_mps_dtype(int dt) {
    if (dt == 1) return MPSDataTypeFloat16;
    if (dt == 2) return MPSDataTypeBFloat16;
    return MPSDataTypeFloat32;
}

static inline void set_err(char *buf, size_t len, NSString *msg) {
    if (!buf || len == 0) return;
    const char *utf8 = msg ? [msg UTF8String] : "unknown MPSGraph error";
    snprintf(buf, len, "%s", utf8 ? utf8 : "unknown MPSGraph error");
}

static inline NSArray<NSNumber *> *make_shape(const int64_t *dims, int ndim) {
    NSMutableArray<NSNumber *> *arr = [NSMutableArray arrayWithCapacity:(NSUInteger)ndim];
    for (int i = 0; i < ndim; i++) {
        [arr addObject:@(dims[i])];
    }
    return arr;
}

// ============================================================================
// Compiled executable wrapper (graph + weight placeholders + feeds)
// ============================================================================

@interface MpsCompiledStage : NSObject
@property (nonatomic, strong) MPSGraphExecutable *executable;
@property (nonatomic, strong) NSArray<MPSGraphTensor *> *inputTensors;   // dynamic inputs first, then weights
@property (nonatomic, strong) NSArray<MPSGraphTensorData *> *weightFeeds; // aligned with inputTensors[numDyn..]
@property (nonatomic, assign) NSUInteger numDynamicInputs;
@end

@implementation MpsCompiledStage
@end

@interface MpsDeFormerHandle : NSObject
@property (nonatomic, strong) id<MTLDevice> mtlDevice;
@property (nonatomic, strong) MPSGraphDevice *graphDevice;
@property (nonatomic, strong) id<MTLCommandQueue> commandQueue;
@property (nonatomic, strong) NSDictionary *config;
@property (nonatomic, assign) MPSDataType dtype;
@property (nonatomic, strong) NSMutableDictionary<NSString *, MPSGraphTensorData *> *weights;
@property (nonatomic, strong) NSMutableDictionary<NSString *, NSArray<NSNumber *> *> *weightShapes;
@property (nonatomic, strong) NSMutableDictionary<NSString *, NSNumber *> *weightDtypes;

// Compiled stages (built once on first forward / init)
@property (nonatomic, strong) MpsCompiledStage *encoderStage;
@property (nonatomic, strong) MpsCompiledStage *expandStage;
@property (nonatomic, strong) NSMutableArray<MpsCompiledStage *> *demixStages;
@property (nonatomic, strong) MpsCompiledStage *contractStage;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, MpsCompiledStage *> *decoderSharedByBatch;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, MpsCompiledStage *> *readoutBySlot;
@end

@implementation MpsDeFormerHandle
@end

// ============================================================================
// Graph-building context (collects weight placeholders automatically)
// ============================================================================

@interface MpsGraphBuilder : NSObject
@property (nonatomic, strong) MPSGraph *graph;
@property (nonatomic, strong) MpsDeFormerHandle *handle;
@property (nonatomic, strong) NSMutableArray<MPSGraphTensor *> *weightPlaceholders;
@property (nonatomic, strong) NSMutableArray<MPSGraphTensorData *> *weightDatas;
@property (nonatomic, strong) NSMutableDictionary<NSString *, MPSGraphTensor *> *usedWeights;
@end

@implementation MpsGraphBuilder

- (instancetype)initWithHandle:(MpsDeFormerHandle *)handle {
    self = [super init];
    if (self) {
        _graph = [[MPSGraph alloc] init];
        _handle = handle;
        _weightPlaceholders = [NSMutableArray array];
        _weightDatas = [NSMutableArray array];
        _usedWeights = [NSMutableDictionary dictionary];
    }
    return self;
}

- (MPSGraphTensor *)w:(NSString *)name {
    MPSGraphTensor *existing = self.usedWeights[name];
    if (existing) return existing;
    MPSGraphTensorData *td = self.handle.weights[name];
    NSArray<NSNumber *> *shape = self.handle.weightShapes[name];
    NSNumber *dtNum = self.handle.weightDtypes[name];
    if (!td || !shape || !dtNum) {
        @throw [NSException exceptionWithName:@"MissingWeight"
                                       reason:[NSString stringWithFormat:@"missing MPS weight: %@", name]
                                     userInfo:nil];
    }
    MPSGraphTensor *ph = [self.graph placeholderWithShape:shape
                                                 dataType:(MPSDataType)[dtNum unsignedIntValue]
                                                     name:name];
    self.usedWeights[name] = ph;
    [self.weightPlaceholders addObject:ph];
    [self.weightDatas addObject:td];
    return ph;
}

- (MpsCompiledStage *)compileWithDynamicInputs:(NSArray<MPSGraphTensor *> *)dynInputs
                                       outputs:(NSArray<MPSGraphTensor *> *)outputs {
    NSMutableArray<MPSGraphTensor *> *allInputs = [NSMutableArray arrayWithArray:dynInputs];
    [allInputs addObjectsFromArray:self.weightPlaceholders];

    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *feeds =
        [NSMutableDictionary dictionaryWithCapacity:allInputs.count];
    for (MPSGraphTensor *t in allInputs) {
        feeds[t] = [[MPSGraphShapedType alloc] initWithShape:t.shape dataType:t.dataType];
    }

    MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
    cd.optimizationLevel = MPSGraphOptimizationLevel0;
    MPSGraphExecutable *exec = [self.graph compileWithDevice:self.handle.graphDevice
                                                       feeds:feeds
                                               targetTensors:outputs
                                            targetOperations:nil
                                       compilationDescriptor:cd];
    MpsCompiledStage *stage = [[MpsCompiledStage alloc] init];
    stage.executable = exec;
    stage.inputTensors = allInputs;
    stage.weightFeeds = [self.weightDatas copy];
    stage.numDynamicInputs = dynInputs.count;
    return stage;
}

@end

// ============================================================================
// Primitive MPSGraph ops matching PyTorch DeFormer bit-for-bit
// ============================================================================

static MPSGraphTensor *mps_cast(MPSGraph *g, MPSGraphTensor *x, MPSDataType dt) {
    if (x.dataType == dt) return x;
    return [g castTensor:x toType:dt name:nil];
}

static MPSGraphTensor *mps_linear(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *w_io, MPSGraphTensor *b_opt) {
    MPSGraphTensor *y = [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:w_io name:nil];
    if (b_opt) {
        y = [g additionWithPrimaryTensor:y secondaryTensor:b_opt name:nil];
    }
    return y;
}

static MPSGraphTensor *mps_gelu(MPSGraph *g, MPSGraphTensor *x) {
    MPSDataType orig = x.dataType;
    MPSGraphTensor *xf = mps_cast(g, x, MPSDataTypeFloat32);
    MPSGraphTensor *inv_sqrt2 = [g constantWithScalar:0.7071067811865475 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *erf_v = [g erfWithTensor:[g multiplicationWithPrimaryTensor:xf secondaryTensor:inv_sqrt2 name:nil] name:nil];
    MPSGraphTensor *out = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:xf secondaryTensor:half name:nil]
                                             secondaryTensor:[g additionWithPrimaryTensor:one secondaryTensor:erf_v name:nil]
                                                        name:nil];
    return mps_cast(g, out, orig);
}

static MPSGraphTensor *mps_silu(MPSGraph *g, MPSGraphTensor *x) {
    MPSGraphTensor *sig = [g sigmoidWithTensor:x name:nil];
    return [g multiplicationWithPrimaryTensor:x secondaryTensor:sig name:nil];
}

static MPSGraphTensor *mps_glu_dim1(MPSGraph *g, MPSGraphTensor *x, NSInteger n, NSInteger two_h, NSInteger t) {
    NSInteger h = two_h / 2;
    MPSGraphTensor *a = [g sliceTensor:x dimension:1 start:0 length:h name:nil];
    MPSGraphTensor *b = [g sliceTensor:x dimension:1 start:h length:h name:nil];
    (void)n; (void)t;
    return [g multiplicationWithPrimaryTensor:a secondaryTensor:[g sigmoidWithTensor:b name:nil] name:nil];
}

static MPSGraphTensor *mps_layernorm_f32(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *w_f32, MPSGraphTensor *b_f32) {
    MPSDataType orig = x.dataType;
    MPSGraphTensor *xf = mps_cast(g, x, MPSDataTypeFloat32);
    NSArray<NSNumber *> *axes = @[@(-1)];
    MPSGraphTensor *mean = [g meanOfTensor:xf axes:axes name:nil];
    MPSGraphTensor *var = [g varianceOfTensor:xf meanTensor:mean axes:axes name:nil];
    MPSGraphTensor *out = [g normalizationWithTensor:xf
                                          meanTensor:mean
                                      varianceTensor:var
                                         gammaTensor:w_f32
                                          betaTensor:b_f32
                                             epsilon:1e-5f
                                                name:nil];
    return mps_cast(g, out, orig);
}

static MPSGraphTensor *mps_rmsnorm_f32(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *scale, NSInteger d) {
    MPSDataType orig = x.dataType;
    MPSGraphTensor *xf = mps_cast(g, x, MPSDataTypeFloat32);
    MPSGraphTensor *sq = [g squareWithTensor:xf name:nil];
    MPSGraphTensor *msq = [g meanOfTensor:sq axes:@[@(-1)] name:nil];
    MPSGraphTensor *eps = [g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *inv = [g reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:msq secondaryTensor:eps name:nil] name:nil];
    MPSGraphTensor *normed = mps_cast(g, [g multiplicationWithPrimaryTensor:xf secondaryTensor:inv name:nil], orig);
    MPSGraphTensor *s4 = [g reshapeTensor:scale withShape:@[@1, @1, @1, @(d)] name:nil];
    return [g multiplicationWithPrimaryTensor:normed secondaryTensor:s4 name:nil];
}

static MPSGraphTensor *mps_groupnorm1_f32(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *w, MPSGraphTensor *b, NSInteger c) {
    MPSDataType orig = x.dataType;
    MPSGraphTensor *xf = mps_cast(g, x, MPSDataTypeFloat32);
    NSArray<NSNumber *> *axes = @[@1, @2];
    MPSGraphTensor *mean = [g meanOfTensor:xf axes:axes name:nil];
    MPSGraphTensor *var = [g varianceOfTensor:xf meanTensor:mean axes:axes name:nil];
    MPSGraphTensor *eps = [g constantWithScalar:1e-5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *centered = [g subtractionWithPrimaryTensor:xf secondaryTensor:mean name:nil];
    MPSGraphTensor *inv = [g reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:var secondaryTensor:eps name:nil] name:nil];
    MPSGraphTensor *normed = mps_cast(g, [g multiplicationWithPrimaryTensor:centered secondaryTensor:inv name:nil], orig);
    MPSGraphTensor *w3 = [g reshapeTensor:w withShape:@[@1, @(c), @1] name:nil];
    MPSGraphTensor *b3 = [g reshapeTensor:b withShape:@[@1, @(c), @1] name:nil];
    return [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:normed secondaryTensor:w3 name:nil]
                        secondaryTensor:b3
                                   name:nil];
}

static MPSGraphTensor *mps_conv1d(
    MPSGraph *g,
    MPSGraphTensor *x, // [N, Cin, T]
    MPSGraphTensor *w, // [Cout, Cin/groups, K]
    MPSGraphTensor *b, // [Cout]
    NSInteger n,
    NSInteger cin,
    NSInteger cout,
    NSInteger t,
    NSInteger k,
    NSInteger pad,
    NSInteger groups
) {
    MPSGraphTensor *x4 = [g reshapeTensor:x withShape:@[@(n), @(cin), @1, @(t)] name:nil];
    MPSGraphTensor *w4 = [g reshapeTensor:w withShape:@[@(cout), @(cin / groups), @1, @(k)] name:nil];
    MPSGraphConvolution2DOpDescriptor *desc =
        [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                         strideInY:1
                                                   dilationRateInX:1
                                                   dilationRateInY:1
                                                            groups:(NSUInteger)groups
                                                       paddingLeft:(NSUInteger)pad
                                                      paddingRight:(NSUInteger)pad
                                                        paddingTop:0
                                                     paddingBottom:0
                                                      paddingStyle:MPSGraphPaddingStyleExplicit
                                                        dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                     weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    MPSGraphTensor *y4 = [g convolution2DWithSourceTensor:x4 weightsTensor:w4 descriptor:desc name:nil];
    if (b) {
        MPSGraphTensor *b4 = [g reshapeTensor:b withShape:@[@1, @(cout), @1, @1] name:nil];
        y4 = [g additionWithPrimaryTensor:y4 secondaryTensor:b4 name:nil];
    }
    return [g reshapeTensor:y4 withShape:@[@(n), @(cout), @(t)] name:nil];
}

static MPSGraphTensor *mps_gated_conv_stack(
    MpsGraphBuilder *mb,
    MPSGraphTensor *x, // [N, C, T]
    NSString *prefix,
    NSInteger n,
    NSInteger c,
    NSInteger t,
    NSInteger depth,
    NSInteger hidden,
    NSInteger kernel
) {
    MPSGraph *g = mb.graph;
    NSInteger pad = kernel / 2;
    for (NSInteger i = 0; i < depth; i++) {
        NSString *lp = [NSString stringWithFormat:@"%@.layers.%ld", prefix, (long)i];
        MPSGraphTensor *h = mps_groupnorm1_f32(
            g, x,
            [mb w:[NSString stringWithFormat:@"%@.norm_in.weight", lp]],
            [mb w:[NSString stringWithFormat:@"%@.norm_in.bias", lp]],
            c
        );
        h = mps_conv1d(
            g, h,
            [mb w:[NSString stringWithFormat:@"%@.expand.weight", lp]],
            [mb w:[NSString stringWithFormat:@"%@.expand.bias", lp]],
            n, c, hidden * 2, t, kernel, pad, 1
        );
        h = mps_glu_dim1(g, h, n, hidden * 2, t);
        h = mps_conv1d(
            g, h,
            [mb w:[NSString stringWithFormat:@"%@.depthwise.weight", lp]],
            [mb w:[NSString stringWithFormat:@"%@.depthwise.bias", lp]],
            n, hidden, hidden, t, kernel, pad, hidden
        );
        h = mps_groupnorm1_f32(
            g, h,
            [mb w:[NSString stringWithFormat:@"%@.norm_hidden.weight", lp]],
            [mb w:[NSString stringWithFormat:@"%@.norm_hidden.bias", lp]],
            hidden
        );
        h = mps_silu(g, h);
        h = mps_conv1d(
            g, h,
            [mb w:[NSString stringWithFormat:@"%@.project.weight", lp]],
            [mb w:[NSString stringWithFormat:@"%@.project.bias", lp]],
            n, hidden, c, t, 1, 0, 1
        );
        x = [g additionWithPrimaryTensor:x secondaryTensor:h name:nil];
    }
    return x;
}

static MPSGraphTensor *mps_rope(
    MPSGraph *g,
    MPSGraphTensor *x, // [B, H, L, D]
    MPSGraphTensor *cos_t,
    MPSGraphTensor *sin_signed_t,
    NSInteger b,
    NSInteger h,
    NSInteger l,
    NSInteger d
) {
    MPSGraphTensor *pairs = [g reshapeTensor:x withShape:@[@(b), @(h), @(l), @(d / 2), @2] name:nil];
    MPSGraphTensor *swapped = [g reverseTensor:pairs axes:@[@4] name:nil];
    swapped = [g reshapeTensor:swapped withShape:@[@(b), @(h), @(l), @(d)] name:nil];
    MPSGraphTensor *p1 = [g multiplicationWithPrimaryTensor:x secondaryTensor:cos_t name:nil];
    MPSGraphTensor *p2 = [g multiplicationWithPrimaryTensor:swapped secondaryTensor:sin_signed_t name:nil];
    return [g additionWithPrimaryTensor:p1 secondaryTensor:p2 name:nil];
}

static MPSGraphTensor *mps_residual_attention(
    MpsGraphBuilder *mb,
    MPSGraphTensor *x, // [B, L, C]
    NSString *prefix,
    NSString *rope_key,
    NSInteger b,
    NSInteger l,
    NSInteger c,
    NSInteger h,
    NSInteger dh
) {
    MPSGraph *g = mb.graph;
    MPSGraphTensor *normed = mps_layernorm_f32(
        g, x,
        [mb w:[NSString stringWithFormat:@"%@.norm.weight", prefix]],
        [mb w:[NSString stringWithFormat:@"%@.norm.bias", prefix]]
    );
    MPSGraphTensor *qkv = mps_linear(
        g, normed,
        [mb w:[NSString stringWithFormat:@"%@.attn.qkv.weight", prefix]],
        [mb w:[NSString stringWithFormat:@"%@.attn.qkv.bias", prefix]]
    );
    // [B, L, 3, H, Dh] -> [3, B, H, L, Dh]
    qkv = [g reshapeTensor:qkv withShape:@[@(b), @(l), @3, @(h), @(dh)] name:nil];
    qkv = [g transposeTensor:qkv permutation:@[@2, @0, @3, @1, @4] name:nil];

    MPSGraphTensor *q = [g reshapeTensor:[g sliceTensor:qkv dimension:0 start:0 length:1 name:nil]
                               withShape:@[@(b), @(h), @(l), @(dh)] name:nil];
    MPSGraphTensor *k = [g reshapeTensor:[g sliceTensor:qkv dimension:0 start:1 length:1 name:nil]
                               withShape:@[@(b), @(h), @(l), @(dh)] name:nil];
    MPSGraphTensor *v = [g reshapeTensor:[g sliceTensor:qkv dimension:0 start:2 length:1 name:nil]
                               withShape:@[@(b), @(h), @(l), @(dh)] name:nil];

    q = mps_rmsnorm_f32(g, q, [mb w:[NSString stringWithFormat:@"%@.attn.q_norm.scale", prefix]], dh);
    k = mps_rmsnorm_f32(g, k, [mb w:[NSString stringWithFormat:@"%@.attn.k_norm.scale", prefix]], dh);

    MPSGraphTensor *cos_t = [mb w:[NSString stringWithFormat:@"__rope.%@.cos", rope_key]];
    MPSGraphTensor *sin_t = [mb w:[NSString stringWithFormat:@"__rope.%@.sin", rope_key]];
    q = mps_rope(g, q, cos_t, sin_t, b, h, l, dh);
    k = mps_rope(g, k, cos_t, sin_t, b, h, l, dh);

    // Native Apple Silicon FlashAttention (zero O(L^2) allocation, arbitrary seq_q/seq_kv!)
    float scale = 1.0f / sqrtf((float)dh);
    MPSGraphTensor *o = [g scaledDotProductAttentionWithQueryTensor:q
                                                          keyTensor:k
                                                        valueTensor:v
                                                              scale:scale
                                                               name:nil];
    o = [g transposeTensor:o permutation:@[@0, @2, @1, @3] name:nil];
    o = [g reshapeTensor:o withShape:@[@(b), @(l), @(c)] name:nil];
    o = mps_linear(
        g, o,
        [mb w:[NSString stringWithFormat:@"%@.attn.out.weight", prefix]],
        [mb w:[NSString stringWithFormat:@"%@.attn.out.bias", prefix]]
    );
    return [g additionWithPrimaryTensor:x secondaryTensor:o name:nil];
}

static MPSGraphTensor *mps_residual_mlp(MpsGraphBuilder *mb, MPSGraphTensor *x, NSString *prefix) {
    MPSGraph *g = mb.graph;
    MPSGraphTensor *normed = mps_layernorm_f32(
        g, x,
        [mb w:[NSString stringWithFormat:@"%@.norm.weight", prefix]],
        [mb w:[NSString stringWithFormat:@"%@.norm.bias", prefix]]
    );
    MPSGraphTensor *h = mps_linear(
        g, normed,
        [mb w:[NSString stringWithFormat:@"%@.mlp.0.weight", prefix]],
        [mb w:[NSString stringWithFormat:@"%@.mlp.0.bias", prefix]]
    );
    h = mps_gelu(g, h);
    h = mps_linear(
        g, h,
        [mb w:[NSString stringWithFormat:@"%@.mlp.2.weight", prefix]],
        [mb w:[NSString stringWithFormat:@"%@.mlp.2.bias", prefix]]
    );
    return [g additionWithPrimaryTensor:x secondaryTensor:h name:nil];
}

static MPSGraphTensor *mps_band_split_up(
    MpsGraphBuilder *mb,
    MPSGraphTensor *x, // [B, Cin, Fr_in, T]
    NSString *prefix,
    NSDictionary *levelCfg,
    NSInteger b,
    NSInteger cout,
    NSInteger t
) {
    MPSGraph *g = mb.graph;
    NSArray *bands = levelCfg[@"bands"];
    NSArray *sizes_after = levelCfg[@"sizes_after"];
    NSArray *sizes_in = levelCfg[@"sizes_in"];
    NSMutableArray<MPSGraphTensor *> *outs = [NSMutableArray arrayWithCapacity:bands.count];
    NSInteger offset = 0;

    for (NSUInteger i = 0; i < bands.count; i++) {
        NSDictionary *bs = bands[i];
        NSInteger stride = [bs[@"stride"] integerValue];
        NSInteger kernel = [bs[@"kernel"] integerValue];
        NSInteger bf = [sizes_after[i] integerValue];
        NSInteger target = [sizes_in[i] integerValue];

        MPSGraphTensor *part = [g sliceTensor:x dimension:2 start:offset length:bf name:nil];
        offset += bf;

        NSInteger up_f = (bf - 1) * stride + kernel;
        MPSGraphConvolution2DOpDescriptor *desc =
            [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                             strideInY:(NSUInteger)stride
                                                       dilationRateInX:1
                                                       dilationRateInY:1
                                                                groups:1
                                                           paddingLeft:0
                                                          paddingRight:0
                                                            paddingTop:0
                                                         paddingBottom:0
                                                          paddingStyle:MPSGraphPaddingStyleExplicit
                                                            dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                         weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        MPSGraphTensor *w = [mb w:[NSString stringWithFormat:@"%@.band_convs.%lu.weight", prefix, (unsigned long)i]];
        MPSGraphTensor *bias = [mb w:[NSString stringWithFormat:@"%@.band_convs.%lu.bias", prefix, (unsigned long)i]];
        MPSGraphTensor *up = [g convolutionTranspose2DWithSourceTensor:part
                                                         weightsTensor:w
                                                           outputShape:@[@(b), @(cout), @(up_f), @(t)]
                                                            descriptor:desc
                                                                  name:nil];
        MPSGraphTensor *b4 = [g reshapeTensor:bias withShape:@[@1, @(cout), @1, @1] name:nil];
        up = [g additionWithPrimaryTensor:up secondaryTensor:b4 name:nil];

        NSInteger trim_start = labs(target - up_f) / 2;
        MPSGraphTensor *trimmed = [g sliceTensor:up dimension:2 start:trim_start length:target name:nil];
        [outs addObject:trimmed];
    }
    return [g concatTensors:outs dimension:2 name:nil];
}

// ============================================================================
// Stage compilation helpers
// ============================================================================

static MpsCompiledStage *build_encoder_stage(MpsDeFormerHandle *h) {
    MpsGraphBuilder *mb = [[MpsGraphBuilder alloc] initWithHandle:h];
    MPSGraph *g = mb.graph;
    NSDictionary *cfg = h.config;
    NSInteger audio_ch = [cfg[@"audio_channels"] integerValue];
    NSInteger n_freq = [cfg[@"n_freq"] integerValue];
    NSInteger n_time = [cfg[@"n_time"] integerValue];
    NSInteger conv_kernel = [cfg[@"conv_kernel"] integerValue];
    NSArray *levels = cfg[@"levels"];

    MPSGraphTensor *spec_f32 = [g placeholderWithShape:@[@1, @(2 * audio_ch), @(n_freq), @(n_time)]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"spec_in"];
    MPSGraphTensor *x = mps_cast(g, spec_f32, h.dtype);

    NSMutableArray<MPSGraphTensor *> *skips = [NSMutableArray arrayWithCapacity:levels.count];
    for (NSUInteger idx = 0; idx < levels.count; idx++) {
        NSDictionary *lv = levels[idx];
        NSString *prefix = [NSString stringWithFormat:@"encoder.%lu", (unsigned long)idx];
        NSInteger c_out = [lv[@"c_out"] integerValue];
        NSInteger merge_pad = [lv[@"merge_pad"] integerValue];
        NSArray *bands = lv[@"bands"];
        NSArray *sizes_in = lv[@"sizes_in"];
        NSArray *sizes_after = lv[@"sizes_after"];
        NSArray *pads_before = lv[@"pads_before"];
        NSArray *pads_after = lv[@"pads_after"];
        NSArray *depths = lv[@"depths"];
        NSArray *hiddens = lv[@"hiddens"];

        NSMutableArray<MPSGraphTensor *> *bandOuts = [NSMutableArray arrayWithCapacity:bands.count];
        NSInteger offset = 0;
        for (NSUInteger bi = 0; bi < bands.count; bi++) {
            NSDictionary *bs = bands[bi];
            NSInteger bf_in = [sizes_in[bi] integerValue];
            NSInteger bf_out = [sizes_after[bi] integerValue];
            NSInteger stride = [bs[@"stride"] integerValue];
            NSInteger pb = [pads_before[bi] integerValue];
            NSInteger pa = [pads_after[bi] integerValue];

            MPSGraphTensor *part = [g sliceTensor:x dimension:2 start:offset length:bf_in name:nil];
            offset += bf_in;

            MPSGraphConvolution2DOpDescriptor *desc =
                [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                                 strideInY:(NSUInteger)stride
                                                           dilationRateInX:1
                                                           dilationRateInY:1
                                                                    groups:1
                                                               paddingLeft:0
                                                              paddingRight:0
                                                                paddingTop:(NSUInteger)pb
                                                             paddingBottom:(NSUInteger)pa
                                                              paddingStyle:MPSGraphPaddingStyleExplicit
                                                                dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                             weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
            MPSGraphTensor *cw = [mb w:[NSString stringWithFormat:@"%@.band_convs.%lu.weight", prefix, (unsigned long)bi]];
            MPSGraphTensor *cb = [mb w:[NSString stringWithFormat:@"%@.band_convs.%lu.bias", prefix, (unsigned long)bi]];
            MPSGraphTensor *conv = [g convolution2DWithSourceTensor:part weightsTensor:cw descriptor:desc name:nil];
            MPSGraphTensor *cb4 = [g reshapeTensor:cb withShape:@[@1, @(c_out), @1, @1] name:nil];
            conv = [g additionWithPrimaryTensor:conv secondaryTensor:cb4 name:nil];

            // Mix over time: [1, C, F, T] -> [F, C, T] -> GatedConvStack -> [1, C, F, T] -> GELU
            MPSGraphTensor *rows = [g transposeTensor:conv permutation:@[@0, @2, @1, @3] name:nil];
            rows = [g reshapeTensor:rows withShape:@[@(bf_out), @(c_out), @(n_time)] name:nil];
            rows = mps_gated_conv_stack(
                mb, rows,
                [NSString stringWithFormat:@"%@.band_mixers.%lu", prefix, (unsigned long)bi],
                bf_out, c_out, n_time,
                [depths[bi] integerValue],
                [hiddens[bi] integerValue],
                conv_kernel
            );
            MPSGraphTensor *mixed = [g reshapeTensor:rows withShape:@[@1, @(bf_out), @(c_out), @(n_time)] name:nil];
            mixed = [g transposeTensor:mixed permutation:@[@0, @2, @1, @3] name:nil];
            mixed = mps_gelu(g, mixed);
            [bandOuts addObject:mixed];
        }

        MPSGraphTensor *skip = [g concatTensors:bandOuts dimension:2 name:nil];
        [skips addObject:skip];

        MPSGraphConvolution2DOpDescriptor *mdesc =
            [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                             strideInY:1
                                                       dilationRateInX:1
                                                       dilationRateInY:1
                                                                groups:1
                                                           paddingLeft:(NSUInteger)merge_pad
                                                          paddingRight:(NSUInteger)merge_pad
                                                            paddingTop:(NSUInteger)merge_pad
                                                         paddingBottom:(NSUInteger)merge_pad
                                                          paddingStyle:MPSGraphPaddingStyleExplicit
                                                            dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                         weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        MPSGraphTensor *mw = [mb w:[NSString stringWithFormat:@"%@.merge.weight", prefix]];
        MPSGraphTensor *mbias = [mb w:[NSString stringWithFormat:@"%@.merge.bias", prefix]];
        MPSGraphTensor *out = [g convolution2DWithSourceTensor:skip weightsTensor:mw descriptor:mdesc name:nil];
        MPSGraphTensor *mb4 = [g reshapeTensor:mbias withShape:@[@1, @(c_out), @1, @1] name:nil];
        x = [g additionWithPrimaryTensor:out secondaryTensor:mb4 name:nil];
    }

    NSMutableArray<MPSGraphTensor *> *outputs = [NSMutableArray arrayWithObject:x];
    [outputs addObjectsFromArray:skips];
    return [mb compileWithDynamicInputs:@[spec_f32] outputs:outputs];
}

static MpsCompiledStage *build_expand_stage(MpsDeFormerHandle *h) {
    MpsGraphBuilder *mb = [[MpsGraphBuilder alloc] initWithHandle:h];
    MPSGraph *g = mb.graph;
    NSDictionary *cfg = h.config;
    NSInteger c_last = [cfg[@"c_last"] integerValue];
    NSInteger fr = [cfg[@"fr_last"] integerValue];
    NSInteger t = [cfg[@"n_time"] integerValue];
    NSInteger k = [cfg[@"n_slots"] integerValue];
    NSInteger width = [cfg[@"slot_width"] integerValue];

    MPSGraphTensor *x = [g placeholderWithShape:@[@1, @(c_last), @(fr), @(t)] dataType:h.dtype name:@"enc_out"];
    MPSGraphTensor *xt = [g transposeTensor:x permutation:@[@0, @2, @3, @1] name:nil]; // [1, Fr, T, C]
    MPSGraphTensor *exp = mps_linear(g, xt, [mb w:@"bottleneck.expand.weight"], [mb w:@"bottleneck.expand.bias"]);
    exp = [g reshapeTensor:exp withShape:@[@1, @(fr), @(t), @(k), @(width)] name:nil];
    exp = [g transposeTensor:exp permutation:@[@0, @3, @1, @2, @4] name:nil]; // [1, K, Fr, T, width]
    MPSGraphTensor *embed = [g reshapeTensor:[mb w:@"bottleneck.embed"] withShape:@[@1, @(k), @1, @1, @(width)] name:nil];
    MPSGraphTensor *out = [g additionWithPrimaryTensor:exp secondaryTensor:embed name:nil];
    return [mb compileWithDynamicInputs:@[x] outputs:@[out]];
}

static MpsCompiledStage *build_demix_block_stage(MpsDeFormerHandle *h, NSInteger layerIdx) {
    MpsGraphBuilder *mb = [[MpsGraphBuilder alloc] initWithHandle:h];
    MPSGraph *g = mb.graph;
    NSDictionary *cfg = h.config;
    NSInteger fr = [cfg[@"fr_last"] integerValue];
    NSInteger t = [cfg[@"n_time"] integerValue];
    NSInteger k = [cfg[@"n_slots"] integerValue];
    NSInteger width = [cfg[@"slot_width"] integerValue];
    NSInteger n_heads = [cfg[@"slot_heads"] integerValue];
    NSInteger dh = width / n_heads;
    NSString *bp = [NSString stringWithFormat:@"bottleneck.blocks.%ld", (long)layerIdx];

    MPSGraphTensor *x_in = [g placeholderWithShape:@[@1, @(k), @(fr), @(t), @(width)] dataType:h.dtype name:@"h_in"];
    MPSGraphTensor *x = x_in;

    // 1. Time attention: [1, K, Fr, T, W] -> [Fr, K*T, W]
    MPSGraphTensor *ht = [g transposeTensor:x permutation:@[@0, @2, @1, @3, @4] name:nil];
    ht = [g reshapeTensor:ht withShape:@[@(fr), @(k * t), @(width)] name:nil];
    ht = mps_residual_attention(mb, ht, [NSString stringWithFormat:@"%@.time_attn", bp], @"demix_time", fr, k * t, width, n_heads, dh);
    x = [g reshapeTensor:ht withShape:@[@1, @(fr), @(k), @(t), @(width)] name:nil];
    x = [g transposeTensor:x permutation:@[@0, @2, @1, @3, @4] name:nil];

    // 2. Freq attention: [1, K, Fr, T, W] -> [T, K*Fr, W]
    MPSGraphTensor *hf = [g transposeTensor:x permutation:@[@0, @3, @1, @2, @4] name:nil];
    hf = [g reshapeTensor:hf withShape:@[@(t), @(k * fr), @(width)] name:nil];
    hf = mps_residual_attention(mb, hf, [NSString stringWithFormat:@"%@.freq_attn", bp], @"demix_freq", t, k * fr, width, n_heads, dh);
    x = [g reshapeTensor:hf withShape:@[@1, @(t), @(k), @(fr), @(width)] name:nil];
    x = [g transposeTensor:x permutation:@[@0, @2, @3, @1, @4] name:nil];

    // 3. MLP over last dim
    x = mps_residual_mlp(mb, x, [NSString stringWithFormat:@"%@.mlp", bp]);
    return [mb compileWithDynamicInputs:@[x_in] outputs:@[x]];
}

static MpsCompiledStage *build_contract_stage(MpsDeFormerHandle *h) {
    MpsGraphBuilder *mb = [[MpsGraphBuilder alloc] initWithHandle:h];
    MPSGraph *g = mb.graph;
    NSDictionary *cfg = h.config;
    NSInteger c_last = [cfg[@"c_last"] integerValue];
    NSInteger fr = [cfg[@"fr_last"] integerValue];
    NSInteger t = [cfg[@"n_time"] integerValue];
    NSInteger k = [cfg[@"n_slots"] integerValue];
    NSInteger width = [cfg[@"slot_width"] integerValue];

    MPSGraphTensor *x = [g placeholderWithShape:@[@1, @(k), @(fr), @(t), @(width)] dataType:h.dtype name:@"h_last"];
    MPSGraphTensor *c = mps_linear(g, x, [mb w:@"bottleneck.contract.weight"], [mb w:@"bottleneck.contract.bias"]);
    MPSGraphTensor *scale = [g reshapeTensor:[mb w:@"bottleneck.affine_scale"] withShape:@[@1, @(k), @1, @1, @(c_last)] name:nil];
    MPSGraphTensor *shift = [g reshapeTensor:[mb w:@"bottleneck.affine_shift"] withShape:@[@1, @(k), @1, @1, @(c_last)] name:nil];
    c = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c secondaryTensor:scale name:nil]
                     secondaryTensor:shift
                                name:nil];
    // [1, K, Fr, T, C] -> [1, K, C, Fr, T]
    MPSGraphTensor *slots_cfirst = [g transposeTensor:c permutation:@[@0, @1, @4, @2, @3] name:nil];
    return [mb compileWithDynamicInputs:@[x] outputs:@[slots_cfirst]];
}

static MpsCompiledStage *build_decoder_shared_stage(MpsDeFormerHandle *h, NSInteger bs) {
    MpsGraphBuilder *mb = [[MpsGraphBuilder alloc] initWithHandle:h];
    MPSGraph *g = mb.graph;
    NSDictionary *cfg = h.config;
    NSArray *levels = cfg[@"levels"];
    NSInteger n_levels = (NSInteger)levels.count;
    NSInteger n_time = [cfg[@"n_time"] integerValue];
    NSInteger c_last = [cfg[@"c_last"] integerValue];
    NSInteger fr_last = [cfg[@"fr_last"] integerValue];

    MPSGraphTensor *slots_all = [g placeholderWithShape:@[@1, @([cfg[@"n_slots"] integerValue]), @(c_last), @(fr_last), @(n_time)]
                                               dataType:h.dtype
                                                   name:@"slots_cfirst"];
    MPSGraphTensor *slot_indices = [g placeholderWithShape:@[@(bs)] dataType:MPSDataTypeInt32 name:@"slot_indices"];

    NSMutableArray<MPSGraphTensor *> *dynInputs = [NSMutableArray arrayWithObjects:slots_all, slot_indices, nil];
    NSMutableArray<MPSGraphTensor *> *skipPhs = [NSMutableArray arrayWithCapacity:(NSUInteger)n_levels];
    for (NSInteger li = 0; li < n_levels; li++) {
        NSDictionary *lv = levels[(NSUInteger)li];
        NSInteger lc = [lv[@"c_out"] integerValue];
        NSInteger lfr = [lv[@"fr_out"] integerValue];
        MPSGraphTensor *sp = [g placeholderWithShape:@[@1, @(lc), @(lfr), @(n_time)]
                                            dataType:h.dtype
                                                name:[NSString stringWithFormat:@"skip_%ld", (long)li]];
        [dynInputs addObject:sp];
        [skipPhs addObject:sp];
    }

    // Gather requested batch of slots: [1, K, C, Fr, T] -> [K, C, Fr, T] -> gather(axis=0) -> [bs, C, Fr, T]
    MPSGraphTensor *slots_4d = [g reshapeTensor:slots_all
                                      withShape:@[@([cfg[@"n_slots"] integerValue]), @(c_last), @(fr_last), @(n_time)]
                                           name:nil];
    MPSGraphTensor *cur = [g gatherWithUpdatesTensor:slots_4d indicesTensor:slot_indices axis:0 batchDimensions:0 name:nil];

    for (NSInteger stage = 0; stage < n_levels; stage++) {
        NSInteger lv_idx = n_levels - 1 - stage;
        NSDictionary *lv = levels[(NSUInteger)lv_idx];
        NSInteger lc = [lv[@"c_out"] integerValue];
        NSInteger lfr = [lv[@"fr_out"] integerValue];
        NSInteger f_heads = [lv[@"fusion_heads"] integerValue];
        NSInteger f_dh = lc / f_heads;

        MPSGraphTensor *skip = skipPhs[(NSUInteger)lv_idx];
        if (bs > 1) {
            skip = [g tileTensor:skip withMultiplier:@[@(bs), @1, @1, @1] name:nil];
        }

        // JointFusionLayer: stack([cur, skip], axis=1) -> [bs, 2, C, Fr, T] -> [bs*Fr, 2*T, C]
        MPSGraphTensor *c5 = [g reshapeTensor:cur withShape:@[@(bs), @1, @(lc), @(lfr), @(n_time)] name:nil];
        MPSGraphTensor *s5 = [g reshapeTensor:skip withShape:@[@(bs), @1, @(lc), @(lfr), @(n_time)] name:nil];
        MPSGraphTensor *st = [g concatTensors:@[c5, s5] dimension:1 name:nil];
        MPSGraphTensor *fh = [g transposeTensor:st permutation:@[@0, @3, @1, @4, @2] name:nil];
        fh = [g reshapeTensor:fh withShape:@[@(bs * lfr), @(2 * n_time), @(lc)] name:nil];

        NSString *fp = [NSString stringWithFormat:@"fusions.%ld", (long)stage];
        NSString *rkey = [NSString stringWithFormat:@"fusion_%ld", (long)stage];
        fh = mps_residual_attention(mb, fh, [NSString stringWithFormat:@"%@.attn", fp], rkey, bs * lfr, 2 * n_time, lc, f_heads, f_dh);
        fh = mps_residual_mlp(mb, fh, [NSString stringWithFormat:@"%@.mlp", fp]);

        // [bs*Fr, 2, T, C] -> [bs*Fr, T, 2*C] -> linear proj -> [bs, C, Fr, T]
        fh = [g reshapeTensor:fh withShape:@[@(bs * lfr), @2, @(n_time), @(lc)] name:nil];
        fh = [g transposeTensor:fh permutation:@[@0, @2, @1, @3] name:nil];
        fh = [g reshapeTensor:fh withShape:@[@(bs * lfr), @(n_time), @(2 * lc)] name:nil];
        fh = mps_linear(g, fh, [mb w:[NSString stringWithFormat:@"%@.proj.weight", fp]], [mb w:[NSString stringWithFormat:@"%@.proj.bias", fp]]);
        fh = [g reshapeTensor:fh withShape:@[@(bs), @(lfr), @(n_time), @(lc)] name:nil];
        cur = [g transposeTensor:fh permutation:@[@0, @3, @1, @2] name:nil];

        // Shared upsampler for all stages except the final readout stage
        if (stage < n_levels - 1) {
            NSInteger c_next = [lv[@"c_in"] integerValue];
            cur = mps_band_split_up(mb, cur, [NSString stringWithFormat:@"upsamplers.%ld", (long)stage], lv, bs, c_next, n_time);
        }
    }

    return [mb compileWithDynamicInputs:dynInputs outputs:@[cur]];
}

static MpsCompiledStage *build_readout_stage(MpsDeFormerHandle *h, NSInteger slotIdx) {
    MpsGraphBuilder *mb = [[MpsGraphBuilder alloc] initWithHandle:h];
    MPSGraph *g = mb.graph;
    NSDictionary *cfg = h.config;
    NSArray *levels = cfg[@"levels"];
    NSDictionary *lv0 = levels[0];
    NSInteger c0 = [lv0[@"c_out"] integerValue];
    NSInteger fr0 = [lv0[@"fr_out"] integerValue];
    NSInteger n_time = [cfg[@"n_time"] integerValue];
    NSInteger audio_ch = [cfg[@"audio_channels"] integerValue];

    MPSGraphTensor *x = [g placeholderWithShape:@[@1, @(c0), @(fr0), @(n_time)] dataType:h.dtype name:@"h_slot"];
    NSInteger last_up = (NSInteger)levels.count - 1;
    NSString *rp = [NSString stringWithFormat:@"upsamplers.%ld.slots.%ld", (long)last_up, (long)slotIdx];
    MPSGraphTensor *out = mps_band_split_up(mb, x, rp, lv0, 1, 2 * audio_ch, n_time);
    MPSGraphTensor *out_f32 = mps_cast(g, out, MPSDataTypeFloat32);
    return [mb compileWithDynamicInputs:@[x] outputs:@[out_f32]];
}

static NSArray<MPSGraphTensorData *> *run_stage(
    MpsDeFormerHandle *h,
    MpsCompiledStage *stage,
    NSArray<MPSGraphTensorData *> *dynFeeds
) {
    NSMutableArray<MPSGraphTensorData *> *inputs = [NSMutableArray arrayWithArray:dynFeeds];
    [inputs addObjectsFromArray:stage.weightFeeds];
    return [stage.executable runWithMTLCommandQueue:h.commandQueue
                                        inputsArray:inputs
                                       resultsArray:nil
                                executionDescriptor:nil];
}

// ============================================================================
// Exported C ABI
// ============================================================================

void *deformer_mps_create(
    const char *config_json,
    int precision,
    const MpsWeightEntry *weights,
    size_t num_weights,
    char *err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        @try {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                set_err(err_buf, err_buf_len, @"No Metal GPU device available");
                return NULL;
            }
            NSError *jsonErr = nil;
            NSData *jdata = [NSData dataWithBytes:config_json length:strlen(config_json)];
            NSDictionary *cfg = [NSJSONSerialization JSONObjectWithData:jdata options:0 error:&jsonErr];
            if (!cfg || jsonErr) {
                set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Invalid MPS config JSON: %@", jsonErr]);
                return NULL;
            }

            MpsDeFormerHandle *h = [[MpsDeFormerHandle alloc] init];
            h.mtlDevice = dev;
            h.graphDevice = [MPSGraphDevice deviceWithMTLDevice:dev];
            h.commandQueue = [dev newCommandQueue];
            h.config = cfg;
            h.dtype = to_mps_dtype(precision);
            h.weights = [NSMutableDictionary dictionaryWithCapacity:num_weights];
            h.weightShapes = [NSMutableDictionary dictionaryWithCapacity:num_weights];
            h.weightDtypes = [NSMutableDictionary dictionaryWithCapacity:num_weights];
            h.demixStages = [NSMutableArray array];
            h.decoderSharedByBatch = [NSMutableDictionary dictionary];
            h.readoutBySlot = [NSMutableDictionary dictionary];

            // Upload all weights into zero-copy Unified Memory MTLBuffers
            for (size_t i = 0; i < num_weights; i++) {
                const MpsWeightEntry *w = &weights[i];
                NSString *name = [NSString stringWithUTF8String:w->name];
                NSArray<NSNumber *> *shape = make_shape(w->shape, w->ndim);
                MPSDataType dt = to_mps_dtype(w->dtype);
                id<MTLBuffer> buf = [dev newBufferWithBytes:w->data
                                                     length:w->byte_len
                                                    options:MTLResourceStorageModeShared];
                if (!buf) {
                    set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Failed to allocate MTLBuffer for %@", name]);
                    return NULL;
                }
                MPSGraphTensorData *td = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:shape dataType:dt];
                h.weights[name] = td;
                h.weightShapes[name] = shape;
                h.weightDtypes[name] = @((unsigned int)dt);
            }

            // Compile core graphs upfront (takes ~1-2s total, zero autotune stall!)
            h.encoderStage = build_encoder_stage(h);
            h.expandStage = build_expand_stage(h);
            NSInteger n_layers = [cfg[@"n_layers"] integerValue];
            for (NSInteger li = 0; li < n_layers; li++) {
                [h.demixStages addObject:build_demix_block_stage(h, li)];
            }
            h.contractStage = build_contract_stage(h);

            return (__bridge_retained void *)h;
        } @catch (NSException *ex) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"MPSGraph init exception: %@ (%@)", ex.name, ex.reason]);
            return NULL;
        }
    }
}

int deformer_mps_forward(
    void *handle_ptr,
    const float *spec_in_f32,
    int n_freq,
    int n_time,
    const int *active_slots,
    int num_active_slots,
    float *spec_out_f32,
    const int *cancel_flag,
    MpsStageCallback cb,
    void *cb_user_data,
    char *err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        @try {
            MpsDeFormerHandle *h = (__bridge MpsDeFormerHandle *)handle_ptr;
            NSDictionary *cfg = h.config;
            NSInteger audio_ch = [cfg[@"audio_channels"] integerValue];
            NSArray *levels = cfg[@"levels"];
            NSInteger n_levels = (NSInteger)levels.count;
            NSInteger n_layers = [cfg[@"n_layers"] integerValue];
            NSInteger fr_last = [cfg[@"fr_last"] integerValue];
            NSInteger width = [cfg[@"slot_width"] integerValue];

            size_t spec_elems = (size_t)(2 * audio_ch * n_freq * n_time);
            id<MTLBuffer> in_buf = [h.mtlDevice newBufferWithBytes:spec_in_f32
                                                            length:spec_elems * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
            MPSGraphTensorData *in_td = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:in_buf
                            shape:@[@1, @(2 * audio_ch), @(n_freq), @(n_time)]
                         dataType:MPSDataTypeFloat32];

            // 1. Encoder
            if (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED)) return 2;
            if (cb) {
                NSDictionary *lastLv = levels.lastObject;
                cb(cb_user_data, 1, (int)n_levels, (int)n_levels, [lastLv[@"c_out"] intValue], [lastLv[@"fr_out"] intValue]);
            }
            NSArray<MPSGraphTensorData *> *enc_res = run_stage(h, h.encoderStage, @[in_td]);
            MPSGraphTensorData *enc_out = enc_res[0];
            NSArray<MPSGraphTensorData *> *skips = [enc_res subarrayWithRange:NSMakeRange(1, (NSUInteger)n_levels)];

            // 2. DeMix Expand -> Blocks -> Contract
            if (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED)) return 2;
            MPSGraphTensorData *cur = run_stage(h, h.expandStage, @[enc_out])[0];
            for (NSInteger li = 0; li < n_layers; li++) {
                if (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED)) return 2;
                if (cb) cb(cb_user_data, 2, (int)(li + 1), (int)n_layers, (int)fr_last, (int)width);
                @autoreleasepool {
                    cur = run_stage(h, h.demixStages[(NSUInteger)li], @[cur])[0];
                }
            }
            if (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED)) return 2;
            MPSGraphTensorData *slots_cfirst = run_stage(h, h.contractStage, @[cur])[0];

            // 3. Shared Decoder (bs=1 fits Apple Silicon SLC cache and compiles once for all 12 stems!)
            //    + PerSlotReadout
            MpsCompiledStage *decStage = h.decoderSharedByBatch[@(1)];
            if (!decStage) {
                decStage = build_decoder_shared_stage(h, 1);
                h.decoderSharedByBatch[@(1)] = decStage;
            }
            for (int pos = 0; pos < num_active_slots; pos++) {
                if (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED)) return 2;
                int slot_idx = active_slots[pos];
                if (cb) cb(cb_user_data, 3, slot_idx, pos, num_active_slots, (int)n_levels);

                int32_t idx_val = (int32_t)slot_idx;
                id<MTLBuffer> idx_buf = [h.mtlDevice newBufferWithBytes:&idx_val
                                                                 length:sizeof(int32_t)
                                                                options:MTLResourceStorageModeShared];
                MPSGraphTensorData *idx_td = [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:idx_buf
                                shape:@[@1]
                             dataType:MPSDataTypeInt32];

                NSMutableArray<MPSGraphTensorData *> *decInputs = [NSMutableArray arrayWithObjects:slots_cfirst, idx_td, nil];
                [decInputs addObjectsFromArray:skips];

                @autoreleasepool {
                    MPSGraphTensorData *h_slot = run_stage(h, decStage, decInputs)[0];
                    MpsCompiledStage *roStage = h.readoutBySlot[@(slot_idx)];
                    if (!roStage) {
                        roStage = build_readout_stage(h, slot_idx);
                        h.readoutBySlot[@(slot_idx)] = roStage;
                    }
                    // Zero-copy: pass h_slot MPSGraphTensorData directly into PerSlotReadout!
                    MPSGraphTensorData *out_td = run_stage(h, roStage, @[h_slot])[0];
                    float *dst = spec_out_f32 + (size_t)pos * spec_elems;
                    [[out_td mpsndarray] readBytes:dst strideBytes:NULL];
                }
            }
            return 0;
        } @catch (NSException *ex) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"MPSGraph forward exception: %@ (%@)", ex.name, ex.reason]);
            return 1;
        }
    }
}

void deformer_mps_destroy(void *handle_ptr) {
    if (!handle_ptr) return;
    @autoreleasepool {
        MpsDeFormerHandle *h = (__bridge_transfer MpsDeFormerHandle *)handle_ptr;
        (void)h;
    }
}
