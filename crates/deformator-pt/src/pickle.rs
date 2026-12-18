use std::collections::HashMap;

use crate::PtError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageDType {
    F32,
    F16,
    BF16,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl StorageDType {
    pub fn elem_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F64 | Self::I64 => 8,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    pub fn from_torch_storage(name: &str) -> Option<Self> {
        match name {
            "FloatStorage" => Some(Self::F32),
            "HalfStorage" => Some(Self::F16),
            "BFloat16Storage" => Some(Self::BF16),
            "DoubleStorage" => Some(Self::F64),
            "LongStorage" => Some(Self::I64),
            "IntStorage" => Some(Self::I32),
            "ShortStorage" => Some(Self::I16),
            "CharStorage" => Some(Self::I8),
            "ByteStorage" => Some(Self::U8),
            "BoolStorage" => Some(Self::Bool),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StorageRef {
    pub dtype: StorageDType,
    pub key: String,
    pub numel: usize,
}

#[derive(Debug, Clone)]
pub struct TensorDesc {
    pub storage: StorageRef,
    pub storage_offset: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

#[derive(Debug, Clone)]
pub enum PickleValue {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Bytes(Vec<u8>),
    List(Vec<PickleValue>),
    Tuple(Vec<PickleValue>),
    Dict(Vec<(PickleValue, PickleValue)>),
    Global(String, String),
    Storage(StorageRef),
    Tensor(TensorDesc),
}

impl PickleValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Bool(b) => Some(if *b { 1 } else { 0 }),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_usize_seq(&self) -> Option<Vec<usize>> {
        let items = match self {
            Self::List(v) | Self::Tuple(v) => v,
            _ => return None,
        };
        items
            .iter()
            .map(|x| x.as_i64().and_then(|v| usize::try_from(v).ok()))
            .collect()
    }

    pub fn as_f64_seq(&self) -> Option<Vec<f64>> {
        let items = match self {
            Self::List(v) | Self::Tuple(v) => v,
            _ => return None,
        };
        items.iter().map(|x| x.as_f64()).collect()
    }

    pub fn as_string_seq(&self) -> Option<Vec<String>> {
        let items = match self {
            Self::List(v) | Self::Tuple(v) => v,
            _ => return None,
        };
        items.iter().map(|x| x.as_str().map(str::to_string)).collect()
    }

    pub fn dict_get(&self, key: &str) -> Option<&PickleValue> {
        match self {
            Self::Dict(pairs) => pairs
                .iter()
                .rev()
                .find(|(k, _)| k.as_str() == Some(key))
                .map(|(_, v)| v),
            _ => None,
        }
    }
}

/// Safe, sandboxed PyTorch pickle VM supporting protocols 2–5.
/// Only whitelisted torch/collections constructors are permitted.
pub fn parse_pickle(data: &[u8]) -> Result<PickleValue, PtError> {
    let mut pos: usize = 0;
    let mut stack: Vec<PickleValue> = Vec::with_capacity(256);
    let mut marks: Vec<usize> = Vec::new();
    let mut memo: HashMap<u32, PickleValue> = HashMap::new();

    let read_u8 = |pos: &mut usize| -> Result<u8, PtError> {
        if *pos >= data.len() {
            return Err(PtError::Pickle("unexpected EOF reading u8".into()));
        }
        let b = data[*pos];
        *pos += 1;
        Ok(b)
    };

    let read_exact = |pos: &mut usize, n: usize| -> Result<&[u8], PtError> {
        if *pos + n > data.len() {
            return Err(PtError::Pickle(format!(
                "unexpected EOF reading {n} bytes at offset {}",
                *pos
            )));
        }
        let slice = &data[*pos..*pos + n];
        *pos += n;
        Ok(slice)
    };

    let read_line = |pos: &mut usize| -> Result<String, PtError> {
        let start = *pos;
        while *pos < data.len() && data[*pos] != b'\n' {
            *pos += 1;
        }
        if *pos >= data.len() {
            return Err(PtError::Pickle("unexpected EOF reading line".into()));
        }
        let s = String::from_utf8(data[start..*pos].to_vec())
            .map_err(|e| PtError::Pickle(format!("invalid utf8 in line: {e}")))?;
        *pos += 1; // consume '\n'
        Ok(s)
    };

    loop {
        let op = read_u8(&mut pos)?;
        match op {
            // PROTO
            0x80 => {
                let _proto = read_u8(&mut pos)?;
            }
            // FRAME (protocol 4+)
            0x95 => {
                let _len = read_exact(&mut pos, 8)?;
            }
            // STOP '.'
            b'.' => {
                return stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("empty stack at STOP".into()));
            }
            // MARK '('
            b'(' => {
                marks.push(stack.len());
            }
            // POP '0'
            b'0' => {
                stack.pop();
            }
            // POP_MARK '1'
            b'1' => {
                let m = marks
                    .pop()
                    .ok_or_else(|| PtError::Pickle("POP_MARK without mark".into()))?;
                stack.truncate(m);
            }
            // DUP '2'
            b'2' => {
                let top = stack
                    .last()
                    .ok_or_else(|| PtError::Pickle("DUP on empty stack".into()))?
                    .clone();
                stack.push(top);
            }
            // NONE 'N'
            b'N' => stack.push(PickleValue::None),
            // NEWTRUE
            0x88 => stack.push(PickleValue::Bool(true)),
            // NEWFALSE
            0x89 => stack.push(PickleValue::Bool(false)),
            // BININT1 'K'
            b'K' => {
                let v = read_u8(&mut pos)?;
                stack.push(PickleValue::Int(v as i64));
            }
            // BININT2 'M'
            b'M' => {
                let b = read_exact(&mut pos, 2)?;
                let v = u16::from_le_bytes([b[0], b[1]]);
                stack.push(PickleValue::Int(v as i64));
            }
            // BININT 'J'
            b'J' => {
                let b = read_exact(&mut pos, 4)?;
                let v = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                stack.push(PickleValue::Int(v as i64));
            }
            // INT 'I'
            b'I' => {
                let line = read_line(&mut pos)?;
                if line == "01" {
                    stack.push(PickleValue::Bool(true));
                } else if line == "00" {
                    stack.push(PickleValue::Bool(false));
                } else {
                    let v: i64 = line
                        .parse()
                        .map_err(|e| PtError::Pickle(format!("bad INT '{line}': {e}")))?;
                    stack.push(PickleValue::Int(v));
                }
            }
            // LONG1
            0x8a => {
                let n = read_u8(&mut pos)? as usize;
                let b = read_exact(&mut pos, n)?;
                stack.push(PickleValue::Int(decode_signed_le(b)?));
            }
            // LONG4
            0x8b => {
                let lb = read_exact(&mut pos, 4)?;
                let n = i32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
                let b = read_exact(&mut pos, n)?;
                stack.push(PickleValue::Int(decode_signed_le(b)?));
            }
            // BINFLOAT 'G'
            b'G' => {
                let b = read_exact(&mut pos, 8)?;
                let v = f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                stack.push(PickleValue::Float(v));
            }
            // SHORT_BINUNICODE
            0x8c => {
                let n = read_u8(&mut pos)? as usize;
                let b = read_exact(&mut pos, n)?;
                let s = String::from_utf8(b.to_vec())
                    .map_err(|e| PtError::Pickle(format!("bad utf8: {e}")))?;
                stack.push(PickleValue::String(s));
            }
            // BINUNICODE 'X'
            b'X' => {
                let lb = read_exact(&mut pos, 4)?;
                let n = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
                let b = read_exact(&mut pos, n)?;
                let s = String::from_utf8(b.to_vec())
                    .map_err(|e| PtError::Pickle(format!("bad utf8: {e}")))?;
                stack.push(PickleValue::String(s));
            }
            // BINUNICODE8
            0x8d => {
                let lb = read_exact(&mut pos, 8)?;
                let n = u64::from_le_bytes(lb.try_into().unwrap()) as usize;
                let b = read_exact(&mut pos, n)?;
                let s = String::from_utf8(b.to_vec())
                    .map_err(|e| PtError::Pickle(format!("bad utf8: {e}")))?;
                stack.push(PickleValue::String(s));
            }
            // SHORT_BINSTRING 'U'
            b'U' => {
                let n = read_u8(&mut pos)? as usize;
                let b = read_exact(&mut pos, n)?;
                stack.push(PickleValue::String(
                    String::from_utf8_lossy(b).into_owned(),
                ));
            }
            // BINSTRING 'T'
            b'T' => {
                let lb = read_exact(&mut pos, 4)?;
                let n = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
                let b = read_exact(&mut pos, n)?;
                stack.push(PickleValue::String(
                    String::from_utf8_lossy(b).into_owned(),
                ));
            }
            // SHORT_BINBYTES 'C'
            b'C' => {
                let n = read_u8(&mut pos)? as usize;
                let b = read_exact(&mut pos, n)?;
                stack.push(PickleValue::Bytes(b.to_vec()));
            }
            // BINBYTES 'B'
            b'B' => {
                let lb = read_exact(&mut pos, 4)?;
                let n = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
                let b = read_exact(&mut pos, n)?;
                stack.push(PickleValue::Bytes(b.to_vec()));
            }
            // EMPTY_LIST ']'
            b']' => stack.push(PickleValue::List(Vec::new())),
            // LIST 'l'
            b'l' => {
                let m = marks
                    .pop()
                    .ok_or_else(|| PtError::Pickle("LIST without mark".into()))?;
                let items = stack.split_off(m);
                stack.push(PickleValue::List(items));
            }
            // APPEND 'a'
            b'a' => {
                let val = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("APPEND underflow".into()))?;
                match stack.last_mut() {
                    Some(PickleValue::List(list)) => list.push(val),
                    _ => return Err(PtError::Pickle("APPEND target is not list".into())),
                }
            }
            // APPENDS 'e'
            b'e' => {
                let m = marks
                    .pop()
                    .ok_or_else(|| PtError::Pickle("APPENDS without mark".into()))?;
                let items = stack.split_off(m);
                match stack.last_mut() {
                    Some(PickleValue::List(list)) => list.extend(items),
                    _ => return Err(PtError::Pickle("APPENDS target is not list".into())),
                }
            }
            // EMPTY_TUPLE ')'
            b')' => stack.push(PickleValue::Tuple(Vec::new())),
            // TUPLE 't'
            b't' => {
                let m = marks
                    .pop()
                    .ok_or_else(|| PtError::Pickle("TUPLE without mark".into()))?;
                let items = stack.split_off(m);
                stack.push(PickleValue::Tuple(items));
            }
            // TUPLE1
            0x85 => {
                let a = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("TUPLE1 underflow".into()))?;
                stack.push(PickleValue::Tuple(vec![a]));
            }
            // TUPLE2
            0x86 => {
                let b = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("TUPLE2 underflow".into()))?;
                let a = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("TUPLE2 underflow".into()))?;
                stack.push(PickleValue::Tuple(vec![a, b]));
            }
            // TUPLE3
            0x87 => {
                let c = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("TUPLE3 underflow".into()))?;
                let b = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("TUPLE3 underflow".into()))?;
                let a = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("TUPLE3 underflow".into()))?;
                stack.push(PickleValue::Tuple(vec![a, b, c]));
            }
            // EMPTY_DICT '}'
            b'}' => stack.push(PickleValue::Dict(Vec::new())),
            // DICT 'd'
            b'd' => {
                let m = marks
                    .pop()
                    .ok_or_else(|| PtError::Pickle("DICT without mark".into()))?;
                let items = stack.split_off(m);
                let mut pairs = Vec::with_capacity(items.len() / 2);
                let mut it = items.into_iter();
                while let Some(k) = it.next() {
                    let v = it
                        .next()
                        .ok_or_else(|| PtError::Pickle("odd items in DICT".into()))?;
                    pairs.push((k, v));
                }
                stack.push(PickleValue::Dict(pairs));
            }
            // SETITEM 's'
            b's' => {
                let v = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("SETITEM underflow".into()))?;
                let k = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("SETITEM underflow".into()))?;
                match stack.last_mut() {
                    Some(PickleValue::Dict(pairs)) => pairs.push((k, v)),
                    _ => return Err(PtError::Pickle("SETITEM target is not dict".into())),
                }
            }
            // SETITEMS 'u'
            b'u' => {
                let m = marks
                    .pop()
                    .ok_or_else(|| PtError::Pickle("SETITEMS without mark".into()))?;
                let items = stack.split_off(m);
                match stack.last_mut() {
                    Some(PickleValue::Dict(pairs)) => {
                        let mut it = items.into_iter();
                        while let Some(k) = it.next() {
                            let v = it
                                .next()
                                .ok_or_else(|| PtError::Pickle("odd items in SETITEMS".into()))?;
                            pairs.push((k, v));
                        }
                    }
                    _ => return Err(PtError::Pickle("SETITEMS target is not dict".into())),
                }
            }
            // BINPUT 'q'
            b'q' => {
                let idx = read_u8(&mut pos)? as u32;
                let top = stack
                    .last()
                    .ok_or_else(|| PtError::Pickle("BINPUT empty stack".into()))?
                    .clone();
                memo.insert(idx, top);
            }
            // LONG_BINPUT 'r'
            b'r' => {
                let b = read_exact(&mut pos, 4)?;
                let idx = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let top = stack
                    .last()
                    .ok_or_else(|| PtError::Pickle("LONG_BINPUT empty stack".into()))?
                    .clone();
                memo.insert(idx, top);
            }
            // MEMOIZE
            0x94 => {
                let idx = memo.len() as u32;
                let top = stack
                    .last()
                    .ok_or_else(|| PtError::Pickle("MEMOIZE empty stack".into()))?
                    .clone();
                memo.insert(idx, top);
            }
            // BINGET 'h'
            b'h' => {
                let idx = read_u8(&mut pos)? as u32;
                let val = memo
                    .get(&idx)
                    .ok_or_else(|| PtError::Pickle(format!("BINGET missing memo {idx}")))?
                    .clone();
                stack.push(val);
            }
            // LONG_BINGET 'j'
            b'j' => {
                let b = read_exact(&mut pos, 4)?;
                let idx = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let val = memo
                    .get(&idx)
                    .ok_or_else(|| PtError::Pickle(format!("LONG_BINGET missing memo {idx}")))?
                    .clone();
                stack.push(val);
            }
            // GLOBAL 'c'
            b'c' => {
                let module = read_line(&mut pos)?;
                let name = read_line(&mut pos)?;
                stack.push(PickleValue::Global(module, name));
            }
            // STACK_GLOBAL
            0x93 => {
                let name = match stack.pop() {
                    Some(PickleValue::String(s)) => s,
                    _ => return Err(PtError::Pickle("STACK_GLOBAL expected string name".into())),
                };
                let module = match stack.pop() {
                    Some(PickleValue::String(s)) => s,
                    _ => return Err(PtError::Pickle("STACK_GLOBAL expected string module".into())),
                };
                stack.push(PickleValue::Global(module, name));
            }
            // BINPERSID 'Q'
            b'Q' => {
                let pid = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("BINPERSID underflow".into()))?;
                let storage = parse_persistent_storage(pid)?;
                stack.push(PickleValue::Storage(storage));
            }
            // REDUCE 'R'
            b'R' => {
                let args = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("REDUCE args underflow".into()))?;
                let func = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("REDUCE func underflow".into()))?;
                let result = eval_reduce(func, args)?;
                stack.push(result);
            }
            // NEWOBJ
            0x81 => {
                let args = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("NEWOBJ args underflow".into()))?;
                let cls = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("NEWOBJ cls underflow".into()))?;
                let result = eval_reduce(cls, args)?;
                stack.push(result);
            }
            // BUILD 'b'
            b'b' => {
                let _state = stack
                    .pop()
                    .ok_or_else(|| PtError::Pickle("BUILD state underflow".into()))?;
                // Top of stack remains the object (e.g., OrderedDict with optional _metadata).
                if stack.is_empty() {
                    return Err(PtError::Pickle("BUILD target underflow".into()));
                }
            }
            // EMPTY_SET / ADDITEMS / FROZENSET (rarely present in metadata)
            0x8f => stack.push(PickleValue::List(Vec::new())),
            0x90 => {
                let m = marks
                    .pop()
                    .ok_or_else(|| PtError::Pickle("ADDITEMS without mark".into()))?;
                let items = stack.split_off(m);
                if let Some(PickleValue::List(list)) = stack.last_mut() {
                    list.extend(items);
                }
            }
            other => {
                return Err(PtError::Pickle(format!(
                    "unsupported pickle opcode 0x{other:02x} at offset {}",
                    pos - 1
                )));
            }
        }
    }
}

fn decode_signed_le(bytes: &[u8]) -> Result<i64, PtError> {
    if bytes.is_empty() {
        return Ok(0);
    }
    if bytes.len() > 8 {
        return Err(PtError::Pickle(format!(
            "integer too wide ({} bytes)",
            bytes.len()
        )));
    }
    let sign = if bytes[bytes.len() - 1] & 0x80 != 0 {
        0xffu8
    } else {
        0x00u8
    };
    let mut buf = [sign; 8];
    buf[..bytes.len()].copy_from_slice(bytes);
    Ok(i64::from_le_bytes(buf))
}

fn parse_persistent_storage(pid: PickleValue) -> Result<StorageRef, PtError> {
    // PyTorch persistent_id format: ("storage", Global("torch", "FloatStorage"), key, location, numel)
    let items = match pid {
        PickleValue::Tuple(v) => v,
        _ => return Err(PtError::Pickle("BINPERSID expected tuple".into())),
    };
    if items.len() < 5 || items[0].as_str() != Some("storage") {
        return Err(PtError::Pickle(format!(
            "unexpected persistent id: {items:?}"
        )));
    }
    let dtype = match &items[1] {
        PickleValue::Global(_, name) => StorageDType::from_torch_storage(name)
            .ok_or_else(|| PtError::Pickle(format!("unsupported torch storage type '{name}'")))?,
        other => {
            return Err(PtError::Pickle(format!(
                "expected Global storage type, got {other:?}"
            )));
        }
    };
    let key = items[2]
        .as_str()
        .ok_or_else(|| PtError::Pickle("storage key must be string".into()))?
        .to_string();
    let numel = items[4]
        .as_i64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| PtError::Pickle("storage numel must be non-negative int".into()))?;
    Ok(StorageRef { dtype, key, numel })
}

fn eval_reduce(func: PickleValue, args: PickleValue) -> Result<PickleValue, PtError> {
    let (module, name) = match func {
        PickleValue::Global(m, n) => (m, n),
        other => {
            return Err(PtError::Pickle(format!(
                "REDUCE expected Global callable, got {other:?}"
            )));
        }
    };

    match (module.as_str(), name.as_str()) {
        ("collections", "OrderedDict") => Ok(PickleValue::Dict(Vec::new())),
        ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
            let arg_list = match args {
                PickleValue::Tuple(v) => v,
                _ => return Err(PtError::Pickle("_rebuild_tensor expected tuple args".into())),
            };
            if arg_list.len() < 4 {
                return Err(PtError::Pickle(
                    "_rebuild_tensor expected at least 4 arguments".into(),
                ));
            }
            let storage = match &arg_list[0] {
                PickleValue::Storage(s) => s.clone(),
                other => {
                    return Err(PtError::Pickle(format!(
                        "_rebuild_tensor arg 0 expected Storage, got {other:?}"
                    )));
                }
            };
            let storage_offset = arg_list[1]
                .as_i64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| PtError::Pickle("invalid storage_offset".into()))?;
            let shape = arg_list[2]
                .as_usize_seq()
                .ok_or_else(|| PtError::Pickle("invalid tensor shape".into()))?;
            let strides = arg_list[3]
                .as_usize_seq()
                .ok_or_else(|| PtError::Pickle("invalid tensor strides".into()))?;
            Ok(PickleValue::Tensor(TensorDesc {
                storage,
                storage_offset,
                shape,
                strides,
            }))
        }
        ("_codecs", "encode") => {
            if let PickleValue::Tuple(mut v) = args {
                if !v.is_empty() {
                    return Ok(v.remove(0));
                }
            }
            Ok(PickleValue::None)
        }
        _ => Err(PtError::UnsafeCallable(format!("{module}.{name}"))),
    }
}
