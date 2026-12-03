//! 纯 Rust PBB 配置解析、评分计划、填充布局与编号置换。

use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

use crate::pbb_score::NameState;

pub const FAMILIES: usize = 10;
pub const NAME_LIMIT: usize = 252;
pub const ENCODED_WIDTH: usize = 15;
pub const FAMILY_NAMES: [&str; FAMILIES] = ["qp", "qd", "pp", "pd", "cqd", "cp", "fp", "wc", "fs", "pj"];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FillSlot {
    pub offset: u32,
    pub width: u32,
    pub radix: u32,
    pub table: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Rules {
    pub enabled: [i32; FAMILIES],
    pub order: [i32; FAMILIES],
    pub minimum: [i32; FAMILIES],
    pub potential: [i32; FAMILIES],
    pub norder: i32,
    pub any: i32,
    pub any_gate: i32,
    pub collect_mode: i32,
    pub eight: i32,
    pub seven: i32,
    pub hp398: i32,
    pub floor: i32,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub team: String,
    pub pattern: String,
    pub backend: String,
    pub cuda_path: String,
    pub team_override: Option<String>,
    pub pattern_override: Option<String>,
    pub count: Option<u64>,
    pub end: Option<u64>,
    pub encode: Option<u64>,
    pub seed: Option<u64>,
    pub decode: Option<String>,
    pub fill_plan: PathBuf,
    pub shuffle: u32,
    pub out: PathBuf,
    pub plan_file: PathBuf,
    pub seconds: u32,
    pub batch: u32,
    pub block: u32,
    pub threads: u32,
    pub validate: u32,
    pub report: u32,
    pub start: u64,
    pub mine: bool,
    pub cpu_scalar: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            team: "shenjack".to_string(),
            pattern: "我也不知道我要测多少 []".to_string(),
            backend: String::new(),
            cuda_path: "split".to_string(),
            team_override: None,
            pattern_override: None,
            count: None,
            end: None,
            encode: None,
            seed: None,
            decode: None,
            fill_plan: PathBuf::new(),
            shuffle: 0,
            out: PathBuf::new(),
            plan_file: PathBuf::new(),
            seconds: 60,
            batch: 0,
            block: 0,
            threads: 6,
            validate: 0,
            report: 10,
            start: 0,
            mine: false,
            cpu_scalar: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FillPlan {
    pub slots: Vec<FillSlot>,
    pub data: Vec<u32>,
    pub domain: u64,
    pub length: usize,
}

impl Default for FillPlan {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            data: Vec::new(),
            domain: 0,
            length: ENCODED_WIDTH,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Shuffle {
    pub kind: u32,
    pub seed: u64,
    pub domain: u64,
    pub shift: u32,
    pub mask: u64,
}

#[derive(Clone, Debug)]
pub struct Launch {
    pub rules: Rules,
    pub prefix: [u8; NAME_LIMIT],
    pub suffix: [u8; NAME_LIMIT],
    pub prefix_len: usize,
    pub suffix_len: usize,
    pub name_len: usize,
    pub fill_len: usize,
    pub shuffle: Shuffle,
    pub fill_slots: Vec<FillSlot>,
    pub fill_data: Vec<u32>,
    pub team_box: [u8; 256],
    pub prefix_box: [u8; 256],
    pub i_pre: u8,
    pub j_pre: u8,
    pub s_pre: u8,
}

fn parse_u64(s: &str) -> Result<u64, String> { s.parse::<u64>().map_err(|_| format!("invalid integer: {s}")) }

fn parse_i32(s: &str) -> Result<i32, String> { s.parse::<i32>().map_err(|_| format!("invalid integer: {s}")) }

fn parse_bounded(s: &str, lo: u32, hi: u32) -> Result<u32, String> {
    let n = s.parse::<u32>().map_err(|_| format!("invalid integer: {s}"))?;
    if n < lo || n > hi {
        return Err(format!("integer out of range: {s}"));
    }
    Ok(n)
}

pub fn parse_arguments(args: &[String]) -> Result<Options, String> {
    let mut o = Options::default();
    let mut timed = false;
    let mut i = 1usize;
    while i < args.len() {
        let key = args[i].as_str();
        if key == "--mine" {
            o.mine = true;
            i += 1;
            continue;
        }
        if i + 1 >= args.len() {
            return Err(format!("参数缺少值：{key}"));
        }
        let val = args[i + 1].as_str();
        i += 2;
        match key {
            "--out" => o.out = PathBuf::from(val),
            "--plan" => o.plan_file = PathBuf::from(val),
            "--backend" => o.backend = val.to_string(),
            "--cuda-path" => o.cuda_path = val.to_string(),
            "--cpu-path" => match val {
                "fast" => o.cpu_scalar = false,
                "scalar" => o.cpu_scalar = true,
                _ => return Err("--cpu-path: fast | scalar".to_string()),
            },
            "--seconds" => {
                o.seconds = parse_bounded(val, 1, 3600)?;
                timed = true;
            }
            "--batch" | "--batch-size" => o.batch = parse_bounded(val, 1, 16_777_216)?,
            "--block" => o.block = parse_bounded(val, 32, 256)?,
            "--threads" | "--thread-count" => o.threads = parse_bounded(val, 1, 64)?,
            "--validate" => o.validate = parse_bounded(val, 1, 10_000_000)?,
            "--start" => o.start = parse_u64(val)?,
            "--count" => o.count = Some(parse_u64(val)?),
            "--end" => o.end = Some(parse_u64(val)?),
            "--report-interval" => o.report = parse_bounded(val, 1, u32::MAX)?,
            "--team" => o.team_override = Some(val.to_string()),
            "--name-template" | "-m" => o.pattern_override = Some(val.to_string()),
            "--fill-plan" => o.fill_plan = PathBuf::from(val),
            "--encode-id" => o.encode = Some(parse_u64(val)?),
            "--decode-fill" => o.decode = Some(val.to_string()),
            "--seed" => o.seed = Some(parse_u64(val)?),
            "--shuffle" => match val {
                "mix" => o.shuffle = 1,
                "affine" => o.shuffle = 2,
                "feistel" => o.shuffle = 3,
                _ => return Err("--shuffle 可选 affine、mix、feistel".to_string()),
            },
            _ => return Err(format!("未知选项：{key}")),
        }
    }

    if o.seed.is_some() && o.shuffle == 0 {
        return Err("--seed 需要配合 --shuffle".to_string());
    }
    if o.encode.is_some() || o.decode.is_some() {
        if (o.encode.is_some() && o.decode.is_some())
            || o.mine
            || timed
            || o.validate != 0
            || o.count.is_some()
            || o.end.is_some()
            || o.start != 0
        {
            return Err("编码或解码不能与测号或范围选项同用".to_string());
        }
        return Ok(o);
    }
    if o.out.as_os_str().is_empty() {
        return Err("请通过 --out 指定新目录；用 --help 查看参数".to_string());
    }
    if o.backend.is_empty() {
        o.backend = "cpu".to_string();
    }
    if o.backend != "cpu" || o.cuda_path != "split" {
        return Err("tswn pbb: --backend cpu".to_string());
    }
    if o.validate != 0 && o.cpu_scalar {
        return Err("--validate: --cpu-path fast".to_string());
    }
    if o.batch == 0 {
        o.batch = 262_144;
    }
    if o.block == 0 {
        o.block = 64;
    }
    let split_block = matches!(o.block, 32 | 64 | 96 | 128);
    if o.block % 32 != 0 || !split_block {
        return Err("WGSL 工作组支持 32/64/128；CUDA split 支持 32/64/96/128；CUDA direct 支持 32 的倍数至 256".to_string());
    }
    if o.mine {
        if timed || o.validate != 0 || (o.count.is_some() && o.end.is_some()) {
            return Err("--mine 可选 --count 或 --end，与 --seconds、--validate 互斥".to_string());
        }
        if let Some(count) = o.count {
            if count > u64::MAX - o.start {
                return Err("start + count 超出 u64 范围".to_string());
            }
            o.end = Some(o.start + count);
        }
    } else if o.end.is_some()
        || o.count.is_some()
        || o.start == u64::MAX
        || (o.validate != 0 && (timed || o.validate as u64 > u64::MAX - o.start))
    {
        return Err("基准仅接受 --seconds 或 --validate，且起始位置须容纳验证范围".to_string());
    }
    Ok(o)
}

fn family_index(key: &str) -> Option<usize> {
    if key == "rh" {
        return Some(8);
    }
    FAMILY_NAMES.iter().position(|&name| name == key)
}

fn split_config_lines(raw: &[u8], err_msg: &str) -> Result<Vec<String>, String> {
    let text = std::str::from_utf8(raw).map_err(|_| err_msg.to_string())?;
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    Ok(text
        .split_terminator('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
        .collect())
}

pub fn parse_rules(opts: &mut Options) -> Result<Rules, String> {
    let mut r = Rules::default();
    if opts.plan_file.as_os_str().is_empty() {
        r.minimum = [5400, 6200, 8000, 8800, 4000, 4100, 4200, 4000, 3900, 4100];
        r.potential = [0, 0, 0, 0, 0, 4500, 4600, 4400, 4300, 4500];
        r.collect_mode = 1;
    } else {
        let raw = fs::read(&opts.plan_file).map_err(|_| "cannot open plan".to_string())?;
        for line in split_config_lines(&raw, "failed reading plan")? {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, val)) = line.split_once('=') else {
                return Err("missing = in plan".to_string());
            };
            match key {
                "team_name" | "team" => opts.team = val.to_string(),
                "template" => opts.pattern = val.to_string(),
                "score_mode" => match val {
                    "all" => r.any = 0,
                    "any" => r.any = 1,
                    _ => return Err("invalid score_mode".to_string()),
                },
                "score_list" => {
                    r.norder = 0;
                    r.enabled = [0; FAMILIES];
                    for token in val.split(',') {
                        let trimmed = token.trim_matches(|c| c == ' ' || c == '\t');
                        if trimmed.is_empty() {
                            continue;
                        }
                        let Some(m) = family_index(trimmed) else {
                            return Err(format!("score_list 中的未知评分族 {token}"));
                        };
                        if r.enabled[m] == 0 {
                            r.enabled[m] = 1;
                            r.order[r.norder as usize] = m as i32;
                            r.norder += 1;
                        }
                    }
                }
                _ if key.starts_with("min_") => {
                    let Some(m) = family_index(&key[4..]) else {
                        return Err(format!("unknown rule: {key}"));
                    };
                    r.minimum[m] = parse_i32(val)?;
                }
                _ if key.starts_with("ptt_") => {
                    let Some(m) = family_index(&key[4..]).filter(|&m| m >= 5) else {
                        return Err(format!("unknown rule: {key}"));
                    };
                    r.potential[m] = parse_i32(val)?;
                }
                "collect_mode" => r.collect_mode = parse_bounded(val, 0, 2)? as i32,
                "c_eight_v_min" => r.eight = parse_i32(val)?,
                "c_seven_v_min" => r.seven = parse_i32(val)?,
                "c_hp398_min" => r.hp398 = parse_i32(val)?,
                "c_hl_min" => r.floor = parse_i32(val)?,
                "output_xp" => {
                    let _ = parse_bounded(val, 0, 1)?;
                }
                _ => return Err(format!("unknown rule: {key}")),
            }
        }
    }
    if let Some(team) = &opts.team_override {
        opts.team = team.clone();
    }
    if let Some(pattern) = &opts.pattern_override {
        opts.pattern = pattern.clone();
    }
    if r.norder == 0 {
        for i in 0..FAMILIES {
            r.order[i] = i as i32;
            r.enabled[i] = 1;
        }
        r.norder = FAMILIES as i32;
    }
    for i in 0..FAMILIES {
        if r.enabled[i] != 0 && (r.minimum[i] > 0 || r.potential[i] > 0) {
            r.any_gate = 1;
        }
    }
    Ok(r)
}

fn is_valid_fill_family(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn validate_no_nul_utf8(bytes: &[u8]) -> Result<&str, String> {
    let s = std::str::from_utf8(bytes).map_err(|_| "填充含无效 UTF-8".to_string())?;
    if s.contains('\0') {
        return Err("填充含无效 UTF-8 或 NUL".to_string());
    }
    Ok(s)
}

fn read_scalar_bytes(text: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos >= text.len() {
        return Err("填充含无效 UTF-8 或 NUL".to_string());
    }
    let slice = &text[*pos..];
    let s = std::str::from_utf8(slice)
        .ok()
        .or_else(|| {
            let valid = std::str::from_utf8(&slice[..slice.len().min(4)]).err()?.valid_up_to();
            (valid > 0).then(|| unsafe { std::str::from_utf8_unchecked(&slice[..valid]) })
        })
        .ok_or_else(|| "填充含无效 UTF-8 或 NUL".to_string())?;
    let ch = s.chars().next().ok_or_else(|| "填充含无效 UTF-8 或 NUL".to_string())?;
    if ch == '\0' {
        return Err("填充含无效 UTF-8 或 NUL".to_string());
    }
    *pos += ch.len_utf8();
    Ok(ch as u32)
}

pub fn load_fill(path: &Path) -> Result<FillPlan, String> {
    let mut plan = FillPlan::default();
    if path.as_os_str().is_empty() {
        return Ok(plan);
    }
    let raw = fs::read(path).map_err(|_| "无法打开填充计划".to_string())?;
    let lines = split_config_lines(&raw, "读取填充文件失败")?;

    enum Source {
        File(String),
        Chars(String),
    }
    let mut sources: BTreeMap<String, Source> = BTreeMap::new();
    let mut format: Option<String> = None;

    for line in lines {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            return Err("填充计划每项需要 key=value".to_string());
        };
        if key == "format" && format.is_none() {
            format = Some(value.to_string());
            continue;
        }
        if let Some(name) = key.strip_prefix("file.") {
            if !is_valid_fill_family(name) || sources.contains_key(name) {
                return Err(format!("未知或重复的填充计划键：{key}"));
            }
            sources.insert(name.to_string(), Source::File(value.to_string()));
        } else if let Some(name) = key.strip_prefix("chars.") {
            if !is_valid_fill_family(name) || sources.contains_key(name) {
                return Err(format!("未知或重复的填充计划键：{key}"));
            }
            sources.insert(name.to_string(), Source::Chars(value.to_string()));
        } else {
            return Err(format!("未知或重复的填充计划键：{key}"));
        }
    }

    let format = format
        .filter(|f| f.len() <= 4096)
        .ok_or_else(|| "填充计划需要有效的 format".to_string())?;

    const TABLE_LIMIT: usize = 1 << 22;
    let mut tables: Vec<u32> = Vec::new();
    let mut loaded: BTreeMap<String, FillSlot> = BTreeMap::new();

    let mut get_slot = |name: &str| -> Result<FillSlot, String> {
        if let Some(&prev) = loaded.get(name) {
            return Ok(prev);
        }
        let mut slot = FillSlot {
            offset: 0,
            width: 0,
            radix: 0,
            table: tables.len() as u32,
        };
        let mut seen: HashSet<String> = HashSet::new();
        let mut append = |entry: &str| -> Result<(), String> {
            if entry.is_empty() || entry.len() > NAME_LIMIT || (slot.width != 0 && entry.len() != slot.width as usize) {
                return Err(format!("填充族条目必须等宽且非空：{name}"));
            }
            if slot.radix == 65536 || tables.len() + entry.len() > TABLE_LIMIT - NAME_LIMIT {
                return Err(format!("填充族或词表超过容量限制：{name}"));
            }
            if !seen.insert(entry.to_string()) {
                return Err(format!("填充族含重复项：{name}"));
            }
            slot.width = entry.len() as u32;
            slot.radix += 1;
            for &b in entry.as_bytes() {
                tables.push(b as u32);
            }
            Ok(())
        };

        let append_chars = |text: &str, append: &mut dyn FnMut(&str) -> Result<(), String>| -> Result<(), String> {
            let bytes = text.as_bytes();
            let mut at = 0usize;
            while at < bytes.len() {
                let begin = at;
                read_scalar_bytes(bytes, &mut at)?;
                append(&text[begin..at])?;
            }
            Ok(())
        };

        if let Some(src) = sources.get(name) {
            match src {
                Source::File(rel) => {
                    let word_path = path.parent().unwrap_or_else(|| Path::new("")).join(rel);
                    let word_raw = fs::read(word_path).map_err(|_| format!("无法打开填充词库：{name}"))?;
                    for word in split_config_lines(&word_raw, "读取填充文件失败")? {
                        let valid = validate_no_nul_utf8(word.as_bytes())?;
                        append(valid)?;
                    }
                }
                Source::Chars(text) => {
                    let valid = validate_no_nul_utf8(text.as_bytes())?;
                    append_chars(valid, &mut append)?;
                }
            }
        } else {
            match name {
                "digits" => append_chars("0123456789", &mut append)?,
                "lower" => append_chars("abcdefghijklmnopqrstuvwxyz", &mut append)?,
                "upper" => append_chars("ABCDEFGHIJKLMNOPQRSTUVWXYZ", &mut append)?,
                "alnum" => append_chars("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", &mut append)?,
                "hanzi" => {
                    for c in 0x4e00u32..=0x9fff {
                        let bytes = [
                            (0xe0 | (c >> 12)) as u8,
                            (0x80 | ((c >> 6) & 63)) as u8,
                            (0x80 | (c & 63)) as u8,
                        ];
                        let s = std::str::from_utf8(&bytes).unwrap();
                        append(s)?;
                    }
                }
                _ => return Err(format!("未定义填充族：{name}")),
            }
        }

        if slot.radix == 0 {
            return Err(format!("填充族没有条目：{name}"));
        }
        loaded.insert(name.to_string(), slot);
        Ok(slot)
    };

    plan.domain = 1;
    let fbytes = format.as_bytes();
    let mut at = 0usize;
    while at < fbytes.len() {
        if fbytes[at] == b'{' {
            let end = fbytes[at + 1..].iter().position(|&b| b == b'}').map(|p| at + 1 + p);
            let Some(end) = end else {
                return Err("无效的 {填充族} 引用".to_string());
            };
            let name = std::str::from_utf8(&fbytes[at + 1..end]).map_err(|_| "无效的 {填充族} 引用".to_string())?;
            if !is_valid_fill_family(name) {
                return Err("无效的 {填充族} 引用".to_string());
            }
            let mut slot = get_slot(name)?;
            slot.offset = plan.data.len() as u32;
            plan.data.resize(plan.data.len() + slot.width as usize, 0);
            plan.slots.push(slot);
            if plan.domain > u64::MAX / slot.radix as u64 {
                return Err("混合字符集容量超过 u64；请减少可变位置".to_string());
            }
            plan.domain *= slot.radix as u64;
            at = end + 1;
        } else {
            let begin = at;
            if read_scalar_bytes(fbytes, &mut at)? == '}' as u32 {
                return Err("填充 format 含未配对的 } 字符".to_string());
            }
            for &b in &fbytes[begin..at] {
                plan.data.push(b as u32);
            }
        }
        if plan.data.len() > NAME_LIMIT {
            return Err("填充长度超过 252 字节".to_string());
        }
    }
    if plan.slots.is_empty() {
        return Err("填充 format 至少需要一个可变位置".to_string());
    }
    plan.length = plan.data.len();
    for slot in &mut plan.slots {
        slot.table += plan.length as u32;
    }
    plan.data.extend_from_slice(&tables);
    Ok(plan)
}

#[inline(always)]
fn fill_hash(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline(always)]
fn unxor(mut x: u64, shift: u32) -> u64 {
    let mut s = shift;
    while s < 64 {
        x ^= x >> s;
        s *= 2;
    }
    x
}

#[inline(always)]
pub fn shuffle_id_dir<const REVERSE: bool>(s: &Shuffle, mut id: u64) -> u64 {
    if s.kind == 0 {
        return id;
    }
    const A: u64 = 0x9e37_79b1;
    const B: u64 = 0x85eb_ca77;
    const INV_A: u64 = 0xcfa4_a56b_0e8b_2f51;
    const INV_B: u64 = 0x59eb_d4de_b6c9_2f47;

    loop {
        id = match s.kind {
            1 => {
                if REVERSE {
                    let x = unxor(id, s.shift).wrapping_mul(INV_B) & s.mask;
                    let x = unxor(x, s.shift).wrapping_mul(INV_A) & s.mask;
                    unxor(x, s.shift).wrapping_sub(s.seed) & s.mask
                } else {
                    let x = id.wrapping_add(s.seed) & s.mask;
                    let x = (x ^ (x >> s.shift)).wrapping_mul(A) & s.mask;
                    let x = (x ^ (x >> s.shift)).wrapping_mul(B) & s.mask;
                    x ^ (x >> s.shift)
                }
            }
            2 => {
                if REVERSE {
                    id.wrapping_sub(s.seed).wrapping_mul(INV_A) & s.mask
                } else {
                    id.wrapping_mul(A).wrapping_add(s.seed) & s.mask
                }
            }
            _ => {
                let ml = ((1u64 << s.shift) - 1) as u32;
                let mr = (s.mask >> s.shift) as u32;
                let s0 = s.seed as u32;
                let s1 = (s.seed >> 32) as u32;
                let mut l = (id as u32) & ml;
                let mut r = (id >> s.shift) as u32;
                if REVERSE {
                    r ^= fill_hash(l.wrapping_add(s0).wrapping_add(0x3c6e_f372)) & mr;
                    l ^= fill_hash(r.wrapping_add(s1).wrapping_add(0x9e37_79b9)) & ml;
                    r ^= fill_hash(l.wrapping_add(s1)) & mr;
                    l ^= fill_hash(r.wrapping_add(s0)) & ml;
                } else {
                    l ^= fill_hash(r.wrapping_add(s0)) & ml;
                    r ^= fill_hash(l.wrapping_add(s1)) & mr;
                    l ^= fill_hash(r.wrapping_add(s1).wrapping_add(0x9e37_79b9)) & ml;
                    r ^= fill_hash(l.wrapping_add(s0).wrapping_add(0x3c6e_f372)) & mr;
                }
                ((r as u64) << s.shift) | ((l as u64) & s.mask)
            }
        };
        if s.domain == 0 || id < s.domain {
            return id;
        }
    }
}

#[inline(always)]
pub fn plain_points(v: u64) -> [u32; 5] {
    [
        0x4e00 + ((v >> 50) & 0x3fff) as u32,
        0x4e00 + ((v >> 36) & 0x3fff) as u32,
        0x4e00 + ((v >> 22) & 0x3fff) as u32,
        0x4e00 + ((v >> 8) & 0x3fff) as u32,
        0x4e00 + (((v & 0xff) << 6) as u32),
    ]
}

#[inline(always)]
pub fn point_bytes(c: u32) -> [u8; 3] {
    [
        (0xe0 | (c >> 12)) as u8,
        (0x80 | ((c >> 6) & 63)) as u8,
        (0x80 | (c & 63)) as u8,
    ]
}

#[inline(always)]
pub fn plain_run(v: u64, out: &mut [u8]) {
    for (i, cp) in plain_points(v).into_iter().enumerate() {
        out[3 * i..3 * i + 3].copy_from_slice(&point_bytes(cp));
    }
}

pub fn make_fill(input: &Launch, id: u64, out: &mut [u8]) {
    let mut id = shuffle_id_dir::<false>(&input.shuffle, id);
    if !input.fill_slots.is_empty() {
        for i in 0..input.fill_len {
            out[i] = input.fill_data[i] as u8;
        }
        for slot in input.fill_slots.iter().rev() {
            let radix = slot.radix as u64;
            let q = id / radix;
            let at = slot.table as usize + (id - q * radix) as usize * slot.width as usize;
            id = q;
            let offset = slot.offset as usize;
            for k in 0..slot.width as usize {
                out[offset + k] = input.fill_data[at + k] as u8;
            }
        }
    } else {
        plain_run(id, out);
    }
}

pub fn make_name(input: &Launch, id: u64, out: &mut [u8; NAME_LIMIT + 1]) {
    out[..input.prefix_len].copy_from_slice(&input.prefix[..input.prefix_len]);
    make_fill(input, id, &mut out[input.prefix_len..input.prefix_len + input.fill_len]);
    let suffix_start = input.prefix_len + input.fill_len;
    out[suffix_start..suffix_start + input.suffix_len].copy_from_slice(&input.suffix[..input.suffix_len]);
    out[input.name_len] = 0;
}

pub fn fill_decode(input: &Launch, text: &str) -> Result<u64, String> {
    let bytes = text.as_bytes();
    let mut id = 0u64;
    if input.fill_slots.is_empty() {
        let legacy = bytes.len() == 18 && &bytes[15..] == "㴁".as_bytes();
        if !legacy && bytes.len() != ENCODED_WIDTH {
            return Err("Base16384 填充长度不符".to_string());
        }
        let mut at = 0usize;
        for i in 0..5 {
            let cp = read_scalar_bytes(bytes, &mut at)?;
            let c = cp.wrapping_sub(0x4e00);
            if c >= 16384 || (i == 4 && (c & 63) != 0) {
                return Err("Base16384 填充值无效".to_string());
            }
            id = if i == 4 {
                (id << 8) | (c >> 6) as u64
            } else {
                (id << 14) | c as u64
            };
        }
        if legacy {
            return Ok(id);
        }
    } else {
        if bytes.len() != input.fill_len {
            return Err("填充长度与布局不符".to_string());
        }
        let mut at = 0usize;
        for slot in &input.fill_slots {
            while at < slot.offset as usize {
                if bytes[at] as u32 != input.fill_data[at] {
                    return Err("填充字面内容与布局不符".to_string());
                }
                at += 1;
            }
            let width = slot.width as usize;
            let mut found = None;
            for digit in 0..slot.radix {
                let start = slot.table as usize + digit as usize * width;
                let word = &input.fill_data[start..start + width];
                if word.iter().zip(&bytes[at..at + width]).all(|(&a, &b)| a == b as u32) {
                    found = Some(digit as u64);
                    break;
                }
            }
            let Some(digit) = found else {
                return Err("填充条目不在字符集中".to_string());
            };
            id = id * slot.radix as u64 + digit;
            at += width;
        }
        while at < bytes.len() {
            if bytes[at] as u32 != input.fill_data[at] {
                return Err("填充字面内容与布局不符".to_string());
            }
            at += 1;
        }
    }
    Ok(shuffle_id_dir::<true>(&input.shuffle, id))
}

pub fn prepare_launch(opts: &Options, rules: Rules, fill: FillPlan) -> Result<Launch, String> {
    let first = opts.pattern.find("[]");
    let multiple = first.is_some_and(|idx| opts.pattern[idx + 2..].contains("[]"));
    if first.is_none()
        || multiple
        || opts.pattern.len() + fill.length - 2 > NAME_LIMIT
        || opts.team.len() > 256
        || opts.pattern.contains('\0')
        || opts.team.contains('\0')
    {
        return Err("PBB 模板需要一个 []，生成结果最多 252 字节，队名最多 256 字节，均不含 NUL".to_string());
    }
    let first = first.unwrap();
    let suffix = &opts.pattern.as_bytes()[first + 2..];
    let prefix_len = first;
    let suffix_len = suffix.len();
    let fill_len = fill.length;
    let name_len = prefix_len + fill_len + suffix_len;

    let raw_mask = if fill.domain != 0 { fill.domain - 1 } else { u64::MAX };
    let mut bits = 0u32;
    let mut v = raw_mask;
    while v != 0 {
        bits += 1;
        v >>= 1;
    }
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let shift = (bits / 2).max(1);

    let mut prefix = [0u8; NAME_LIMIT];
    prefix[..prefix_len].copy_from_slice(&opts.pattern.as_bytes()[..prefix_len]);
    let mut suffix_buf = [0u8; NAME_LIMIT];
    suffix_buf[..suffix_len].copy_from_slice(suffix);

    let mut launch = Launch {
        rules,
        prefix,
        suffix: suffix_buf,
        prefix_len,
        suffix_len,
        name_len,
        fill_len,
        shuffle: Shuffle {
            kind: opts.shuffle,
            seed: opts.seed.unwrap_or(0),
            domain: fill.domain,
            shift,
            mask,
        },
        fill_slots: fill.slots,
        fill_data: fill.data,
        team_box: [0u8; 256],
        prefix_box: [0u8; 256],
        i_pre: 0,
        j_pre: 0,
        s_pre: 0,
    };

    let mut sample = [0u8; NAME_LIMIT + 1];
    make_name(&launch, 0, &mut sample);
    let mut seed = NameState::default();
    seed.load_team(opts.team.as_bytes());
    seed.prelen = prefix_len + 1;
    seed.load_prefix(&sample[..=name_len], name_len);
    launch.team_box = seed.val_base;
    launch.prefix_box = seed.val_base2;
    launch.i_pre = seed.i_pre;
    launch.j_pre = seed.j_pre;
    launch.s_pre = seed.s_pre;

    Ok(launch)
}
