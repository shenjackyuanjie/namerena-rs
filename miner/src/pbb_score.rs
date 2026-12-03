//! 纯 Rust PBB 标量精确评分引擎（对应原版 `name.hpp`、`utils.hpp`、`scoring_1124.hpp`）。
//!
//! 用于对通过 Q 门筛选的候选（约 0.01%）以及 `--cpu-path scalar` 基线进行严格浮点精算。

use crate::pbb_config::{FAMILIES, Launch, NAME_LIMIT, Rules};
use crate::pbb_models::{
    FAM_GATE, GATE_SK_A, GATE_SK_B, GATE_SK_C, GATE_SK_TA, GATE_SK_TB, GATE_SK_TC, MODEL_CP0, MODEL_CQD0, MODEL_CQD3, MODEL_FP0,
    MODEL_FS0, MODEL_PD0, MODEL_PJ0, MODEL_PP0, MODEL_QD0, MODEL_QP0, MODEL_WC0, POLY_TABLE_1124,
};

const N: usize = 256;
const M: usize = 128;
const K: usize = 64;
const SKILL_CNT: usize = 40;

pub const M_QP: usize = 0;
pub const M_QD: usize = 1;
pub const M_PP: usize = 2;
pub const M_PD: usize = 3;
pub const M_CQD: usize = 4;
pub const M_CP: usize = 5;
pub const M_FP: usize = 6;
pub const M_WC: usize = 7;
pub const M_FS: usize = 8;
pub const M_PJ: usize = 9;

// ===== 一阶 Q 门常量与核心函数（与 `pbb_front.rs` 共用）=====

const P_MAX: i32 = 63;
const X0_MAX: i32 = 406;

const F_W0: i32 = 431;
const F_W1: i32 = 813;
const F_W2: i32 = 807;
const F_W3: i32 = 1000;
const F_W4: i32 = 989;
const F_W5: i32 = 812;
const F_W6: i32 = 966;
const F_W7: i32 = 924;
const F_TH: i32 = 451_667;

const R_W0: i32 = 372;
const R_W1: i32 = 326;
const R_W2: i32 = 791;
const R_W3: i32 = 1000;
const R_W4: i32 = 542;
const R_W5: i32 = 562;
const R_W6: i32 = 906;
const R_W7: i32 = 928;
const R_TH: i32 = 331_652;

const S_W0: i32 = 215;
const S_W1: i32 = 44;
const S_W2: i32 = 486;
const S_W3: i32 = 815;
const S_W4: i32 = 74;
const S_W5: i32 = 86;
const S_W6: i32 = 563;
const S_W7: i32 = 1000;
const S_TH: i32 = 204_325;

const T_W0: i32 = 51;
const T_W1: i32 = 54;
const T_W2: i32 = 372;
const T_W3: i32 = 750;
const T_W4: i32 = -282;
const T_W5: i32 = 42;
const T_W6: i32 = 12;
const T_W7: i32 = 1000;
const T_TH: i32 = 125_128;

const fn pos(w: i32) -> i32 { if w > 0 { w } else { 0 } }

const F_REM2: i32 = F_W1 * P_MAX + F_W4 * P_MAX + F_W5 * P_MAX + F_W0 * X0_MAX;
const R_REM2: i32 = R_W1 * P_MAX + R_W4 * P_MAX + R_W5 * P_MAX + R_W0 * X0_MAX;
const S_REM2: i32 = pos(S_W1) * P_MAX + pos(S_W4) * P_MAX + pos(S_W5) * P_MAX + pos(S_W0) * X0_MAX;
const T_REM2: i32 = pos(T_W1) * P_MAX + pos(T_W4) * P_MAX + pos(T_W5) * P_MAX + pos(T_W0) * X0_MAX;
const F_REM3: i32 = F_W0 * X0_MAX;
const R_REM3: i32 = R_W0 * X0_MAX;
const S_REM3: i32 = pos(S_W0) * X0_MAX;
const T_REM3: i32 = pos(T_W0) * X0_MAX;

#[inline(always)]
pub fn median(a: u8, b: u8, c: u8) -> u8 { a.max(b).min(c).max(a.min(b)) }

#[inline(always)]
fn cswap(b: &mut [u8; 10], i: usize, j: usize) {
    let (x, y) = (b[i], b[j]);
    b[i] = x.min(y);
    b[j] = x.max(y);
}

/// 29 次比较交换的升序排序网络，与 C++ `sort10_net` / `sort10` 逐值等价。
#[inline(always)]
pub fn sort10_net(b: &mut [u8; 10]) {
    const PAIRS: [(usize, usize); 29] = [
        (0, 5),
        (1, 6),
        (2, 7),
        (3, 8),
        (4, 9),
        (0, 3),
        (1, 4),
        (5, 8),
        (6, 9),
        (0, 2),
        (3, 6),
        (7, 9),
        (0, 1),
        (2, 4),
        (5, 7),
        (8, 9),
        (1, 2),
        (3, 5),
        (4, 6),
        (7, 8),
        (1, 3),
        (2, 5),
        (4, 7),
        (6, 8),
        (2, 3),
        (6, 7),
        (3, 4),
        (5, 6),
        (4, 5),
    ];
    for (i, j) in PAIRS {
        cswap(b, i, j);
    }
}

/// 四平面整数门控（同时写回 `props[0..7]`）。
#[inline(always)]
pub fn gate_level_with_props(nb: &[u8], props: &mut [i32; 7]) -> u8 {
    let p7 = median(nb[28], nb[29], nb[30]) as i32;
    props[6] = p7;
    if p7 < 27 {
        return 0;
    }
    let p2 = median(nb[13], nb[14], nb[15]) as i32;
    let p3 = median(nb[16], nb[17], nb[18]) as i32;
    let p6 = median(nb[25], nb[26], nb[27]) as i32;
    props[1] = p2;
    props[2] = p3;
    props[5] = p6;

    let fa = F_W7 * p7 + F_W2 * p2 + F_W3 * p3 + F_W6 * p6;
    let ra = R_W7 * p7 + R_W2 * p2 + R_W3 * p3 + R_W6 * p6;
    let sa = S_W7 * p7 + S_W2 * p2 + S_W3 * p3 + S_W6 * p6;
    let ta = T_W7 * p7 + T_W2 * p2 + T_W3 * p3 + T_W6 * p6;
    if fa + F_REM2 < F_TH && ra + R_REM2 < R_TH && sa + S_REM2 < S_TH && ta + T_REM2 < T_TH {
        return 0;
    }
    let p1 = median(nb[10], nb[11], nb[12]) as i32;
    let p4 = median(nb[19], nb[20], nb[21]) as i32;
    let p5 = median(nb[22], nb[23], nb[24]) as i32;
    props[0] = p1;
    props[3] = p4;
    props[4] = p5;

    let fb = fa + F_W1 * p1 + F_W4 * p4 + F_W5 * p5;
    let rb = ra + R_W1 * p1 + R_W4 * p4 + R_W5 * p5;
    let sb = sa + S_W1 * p1 + S_W4 * p4 + S_W5 * p5;
    let tb = ta + T_W1 * p1 + T_W4 * p4 + T_W5 * p5;
    if fb + F_REM3 < F_TH && rb + R_REM3 < R_TH && sb + S_REM3 < S_TH && tb + T_REM3 < T_TH {
        return 0;
    }
    let mut b: [u8; 10] = nb[..10].try_into().unwrap();
    sort10_net(&mut b);
    let x0 = 154 + b[3] as i32 + b[4] as i32 + b[5] as i32 + b[6] as i32;
    if fb + F_W0 * x0 >= F_TH {
        return 2;
    }
    if rb + R_W0 * x0 >= R_TH || sb + S_W0 * x0 >= S_TH || tb + T_W0 * x0 >= T_TH {
        return 1;
    }
    0
}

#[inline(always)]
pub fn gate_level_of(nb: &[u8]) -> u8 {
    let mut props = [0i32; 7];
    gate_level_with_props(nb, &mut props)
}

// ===== Name 状态机（标量路径）=====

#[derive(Clone)]
pub struct NameState {
    pub val: [u8; N],
    pub ual: [u8; N],
    pub val_base: [u8; N],
    pub val_base2: [u8; N],
    pub name_base: [u8; M],
    pub freq: [u8; 16],
    pub skill: [u8; SKILL_CNT],
    pub p: u8,
    pub q: u8,
    pub i_pre: u8,
    pub j_pre: u8,
    pub s_pre: u8,
    pub q_len: i32,
    pub v: i32,
    pub prelen: usize,
    pub namelen: usize,
}

impl Default for NameState {
    fn default() -> Self {
        Self {
            val: [0; N],
            ual: [0; N],
            val_base: [0; N],
            val_base2: [0; N],
            name_base: [0; M],
            freq: [0; 16],
            skill: [0; SKILL_CNT],
            p: 0,
            q: 0,
            i_pre: 0,
            j_pre: 0,
            s_pre: 0,
            q_len: -1,
            v: 0,
            prelen: 0,
            namelen: 0,
        }
    }
}

impl NameState {
    pub fn init_candidate(&mut self, input: &Launch) {
        self.val_base = input.team_box;
        self.val_base2 = input.prefix_box;
        self.prelen = input.prefix_len + 1;
        self.namelen = input.name_len;
        self.i_pre = input.i_pre;
        self.j_pre = input.j_pre;
        self.s_pre = input.s_pre;
    }

    pub fn load_team(&mut self, team: &[u8]) {
        let t_len = team.len() + 1;
        for (i, slot) in self.val_base.iter_mut().enumerate() {
            *slot = i as u8;
        }
        let mut s = 0u8;
        for i in 0..N {
            let rem = i % t_len;
            if rem != 0 {
                s = s.wrapping_add(team[rem - 1]);
            }
            s = s.wrapping_add(self.val_base[i]);
            self.val_base.swap(i, s as usize);
        }
    }

    pub fn load_prefix(&mut self, name: &[u8], name_len: usize) {
        self.val_base2 = self.val_base;
        self.namelen = name_len;
        let mut s = 0u8;
        let mut j = name_len;
        let mut i = 0usize;
        while i < self.prelen {
            s = s.wrapping_add(name[j]).wrapping_add(self.val_base2[i]);
            self.val_base2.swap(i, s as usize);
            j = if j == name_len { 0 } else { j + 1 };
            i += 1;
        }
        self.i_pre = i as u8;
        if self.i_pre == 0 {
            self.j_pre = name_len as u8;
            self.s_pre = 0;
        } else {
            self.j_pre = j as u8;
            self.s_pre = s;
        }
    }

    pub fn load_name(&mut self, name: &[u8]) {
        self.q_len = -1;
        self.val = self.val_base2;
        let mut s = self.s_pre;
        let mut j = self.j_pre as usize;
        for i in (self.i_pre as usize)..N {
            s = s.wrapping_add(name[j]).wrapping_add(self.val[i]);
            self.val.swap(i, s as usize);
            j = if j == self.namelen { 0 } else { j + 1 };
        }
        s = 0;
        j = self.namelen;
        for i in 0..N {
            s = s.wrapping_add(name[j]).wrapping_add(self.val[i]);
            self.val.swap(i, s as usize);
            j = if j == self.namelen { 0 } else { j + 1 };
        }

        for i in 0..96 {
            self.ual[i] = self.val[i].wrapping_mul(181).wrapping_add(160);
        }
        for i in 0..96 {
            if self.q_len >= 30 {
                break;
            }
            let u = self.ual[i];
            if (89..217).contains(&u) {
                self.q_len += 1;
                self.name_base[self.q_len as usize] = u & 63;
            }
        }
        if self.q_len < 30 {
            for i in 96..N {
                self.ual[i] = self.val[i].wrapping_mul(181).wrapping_add(160);
            }
            for i in 96..N {
                if self.q_len >= 30 {
                    break;
                }
                let u = self.ual[i];
                if (89..217).contains(&u) {
                    self.q_len += 1;
                    self.name_base[self.q_len as usize] = u & 63;
                }
            }
        }

        self.v = 0;
        self.v += median(self.name_base[28], self.name_base[29], self.name_base[30]) as i32;
        if self.v < 24 {
            return;
        }
        self.v += median(self.name_base[13], self.name_base[14], self.name_base[15]) as i32;
        self.v += median(self.name_base[16], self.name_base[17], self.name_base[18]) as i32;
        self.v += median(self.name_base[25], self.name_base[26], self.name_base[27]) as i32;
        if self.v < 165 {
            return;
        }
        self.v += median(self.name_base[10], self.name_base[11], self.name_base[12]) as i32;
        self.v += median(self.name_base[19], self.name_base[20], self.name_base[21]) as i32;
        self.v += median(self.name_base[22], self.name_base[23], self.name_base[24]) as i32;
        if self.v < 250 {
            return;
        }
        let mut head: [u8; 10] = self.name_base[..10].try_into().unwrap();
        sort10_net(&mut head);
        self.name_base[..10].copy_from_slice(&head);
        self.v +=
            (154 + self.name_base[3] as i32 + self.name_base[4] as i32 + self.name_base[5] as i32 + self.name_base[6] as i32) / 3;
    }

    pub fn loading_name(&mut self, name_no_nul: &[u8]) {
        self.val = self.val_base;
        self.q_len = -1;
        let t_len = name_no_nul.len() + 1;
        for _ in 0..2 {
            let mut s = 0u8;
            for i in 0..N {
                let rem = i % t_len;
                if rem != 0 {
                    s = s.wrapping_add(name_no_nul[rem - 1]);
                }
                s = s.wrapping_add(self.val[i]);
                self.val.swap(i, s as usize);
            }
        }
        for i in 0..96 {
            self.ual[i] = self.val[i].wrapping_mul(181).wrapping_add(160);
        }
        for i in 0..96 {
            if self.q_len >= 30 {
                break;
            }
            let u = self.ual[i];
            if (89..217).contains(&u) {
                self.q_len += 1;
                self.name_base[self.q_len as usize] = u & 63;
            }
        }
        if self.q_len < 30 {
            for i in 96..N {
                self.ual[i] = self.val[i].wrapping_mul(181).wrapping_add(160);
            }
            for i in 96..N {
                if self.q_len >= 30 {
                    break;
                }
                let u = self.ual[i];
                if (89..217).contains(&u) {
                    self.q_len += 1;
                    self.name_base[self.q_len as usize] = u & 63;
                }
            }
        }
        self.v = 0;
        self.v += median(self.name_base[10], self.name_base[11], self.name_base[12]) as i32;
        self.v += median(self.name_base[13], self.name_base[14], self.name_base[15]) as i32;
        self.v += median(self.name_base[16], self.name_base[17], self.name_base[18]) as i32;
        self.v += median(self.name_base[19], self.name_base[20], self.name_base[21]) as i32;
        self.v += median(self.name_base[22], self.name_base[23], self.name_base[24]) as i32;
        self.v += median(self.name_base[25], self.name_base[26], self.name_base[27]) as i32;
        self.v += median(self.name_base[28], self.name_base[29], self.name_base[30]) as i32;
        let mut head: [u8; 10] = self.name_base[..10].try_into().unwrap();
        sort10_net(&mut head);
        self.name_base[..10].copy_from_slice(&head);
        self.v +=
            (154 + self.name_base[3] as i32 + self.name_base[4] as i32 + self.name_base[5] as i32 + self.name_base[6] as i32) / 3;
    }

    #[inline(always)]
    fn m(&mut self) -> u8 {
        self.p = self.p.wrapping_add(1);
        self.q = self.q.wrapping_add(self.val[self.p as usize]);
        self.val.swap(self.p as usize, self.q as usize);
        let idx = self.val[self.p as usize].wrapping_add(self.val[self.q as usize]);
        self.val[idx as usize]
    }

    #[inline(always)]
    fn next_skill_rand(&mut self) -> usize {
        let u = self.m() as usize;
        ((u << 8) | (self.m() as usize)) % SKILL_CNT
    }

    pub fn calc_skills(&mut self) {
        self.q_len = -1;
        for i in 0..N {
            self.ual[i] = self.val[i].wrapping_mul(181).wrapping_add(71);
        }
        for i in 0..N {
            let u = self.ual[i];
            if (u & 0x80) == 0 {
                self.q_len += 1;
                self.name_base[self.q_len as usize] = u.wrapping_add(89) & 63;
            }
        }
        for (i, slot) in self.skill.iter_mut().enumerate() {
            *slot = i as u8;
        }
        self.freq = [0; 16];
        self.p = 0;
        self.q = 0;

        let mut s = 0usize;
        for _ in 0..2 {
            for i in 0..SKILL_CNT {
                s = (s + self.next_skill_rand() + self.skill[i] as usize) % SKILL_CNT;
                self.skill.swap(i, s);
            }
        }
        let mut last: i32 = -1;
        for j in 0..16 {
            let base = K + j * 4;
            let p = self.name_base[base]
                .min(self.name_base[base + 1])
                .min(self.name_base[base + 2])
                .min(self.name_base[base + 3]);
            if p > 10 && self.skill[j] < 35 {
                self.freq[j] = p - 10;
                if self.skill[j] < 25 {
                    last = j as i32;
                }
            } else {
                self.freq[j] = 0;
            }
        }
        if last != -1 {
            self.freq[last as usize] <<= 1;
        }
        if self.freq[14] != 0 && last != 14 {
            let add = self.name_base[60].min(self.name_base[61]).min(self.freq[14]);
            self.freq[14] += add;
        }
        if self.freq[15] != 0 && last != 15 {
            let add = self.name_base[62].min(self.name_base[63]).min(self.freq[15]);
            self.freq[15] += add;
        }
    }
}

// ===== 评分模型与派生特征 =====

#[derive(Clone, Copy)]
pub struct ScorePlan {
    pub comp: [bool; FAMILIES],
    pub order: [usize; FAMILIES],
    pub norder: usize,
    pub any_mode: bool,
    pub minv: [i32; FAMILIES],
    pub pttv: [i32; FAMILIES],
}

impl ScorePlan {
    pub fn from_rules(rules: &Rules) -> Self {
        let mut plan = Self {
            comp: [false; FAMILIES],
            order: [0; FAMILIES],
            norder: rules.norder.max(0) as usize,
            any_mode: rules.any != 0,
            minv: rules.minimum,
            pttv: rules.potential,
        };
        for m in 0..FAMILIES {
            plan.comp[m] = rules.enabled[m] != 0;
            plan.order[m] = rules.order[m].max(0) as usize;
        }
        plan
    }
}

#[derive(Clone, Default)]
pub struct ScoreResult {
    pub xp: i32,
    pub xd: i32,
    pub sc: [i32; FAMILIES],
    pub sc_max: [i32; FAMILIES],
    pub sum: i32,
    pub props: [i32; 8],
    pub skills: [i32; 16],
    pub freqs: [i32; 16],
    pub flag3: i32,
    pub shadow: i32,
    pub flag: bool,
    pub illusion_freq: i32,
    pub qp_reference_pp: i32,
    pub qp_reference_qp: i32,
    pub illusion_effective: f64,
    pub shadow_strength: f64,
    pub qp_deduction: f64,
}

#[derive(Clone, Copy, Default)]
pub struct Flags {
    pub keep: bool,
    pub blue: bool,
    pub ptt: bool,
}

#[derive(Clone)]
pub struct Record {
    pub index: u32,
    pub passed: bool,
    pub keep: bool,
    pub blue: bool,
    pub ptt: bool,
    pub xp: i32,
    pub xd: i32,
    pub sum: i32,
    pub tag: i32,
    pub shadow: i32,
    pub illusion: i32,
    pub pp_ref: i32,
    pub qp_ref: i32,
    pub scores: [i32; FAMILIES],
    pub potential: [i32; FAMILIES],
    pub props: [i32; 8],
    pub ids: [i32; 16],
    pub freqs: [i32; 16],
    pub effective: f64,
    pub strength: f64,
    pub deduction: f64,
}

impl Default for Record {
    fn default() -> Self {
        Self {
            index: 0,
            passed: false,
            keep: false,
            blue: false,
            ptt: false,
            xp: 0,
            xd: 0,
            sum: 0,
            tag: 0,
            shadow: 0,
            illusion: 0,
            pp_ref: 0,
            qp_ref: 0,
            scores: [0; FAMILIES],
            potential: [0; FAMILIES],
            props: [0; 8],
            ids: [0; 16],
            freqs: [0; 16],
            effective: 0.0,
            strength: 0.0,
            deduction: 0.0,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Counts {
    pub written: u32,
    pub passed: u32,
    pub keep: u32,
    pub blue: u32,
    pub ptt: u32,
    pub eligible: u32,
}

#[inline(always)]
fn qp_shadow_deduction(u: f64, s: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    let f = (0.000_194_220_673_611_168_7 * s - 0.249_322_350_190_374_52) * s + 82.481_566_692_197_84;
    let deduction = u * f;
    if deduction > 0.0 { deduction } else { 0.0 }
}

#[inline(always)]
fn score_normal_pass(pl: &ScorePlan, r: &ScoreResult, m: usize) -> bool { pl.comp[m] && pl.minv[m] > 0 && r.sc[m] >= pl.minv[m] }

pub fn score_output_keep(pl: &ScorePlan, r: &ScoreResult, any_gate: bool) -> bool {
    if !r.flag {
        return false;
    }
    if !any_gate {
        return true;
    }
    for m in 0..FAMILIES {
        if pl.comp[m] {
            if score_normal_pass(pl, r, m) {
                return true;
            }
            if pl.pttv[m] > 0 && r.sc_max[m] >= pl.pttv[m] {
                return true;
            }
        }
    }
    false
}

#[inline]
fn poly_1124(xp: &mut [f64; 1123], x: &[f64]) {
    for (dst, entry) in xp.iter_mut().zip(&POLY_TABLE_1124) {
        *dst = if entry.is_pair {
            x[entry.p as usize] * x[entry.q as usize]
        } else {
            x[entry.p as usize]
        };
    }
}

/// 严格顺序标量累加（`float` 权重逐项转 `double`，禁止 FMA 融合），与 C++ `/fp:strict` 标量路径一致。
#[inline]
fn dot_1124_f(xa: &[f64; 1123], m: &[f32; 1124]) -> f64 {
    let mut s = m[0] as f64;
    for i in 0..1123 {
        s += xa[i] * (m[i + 1] as f64);
    }
    s
}

#[inline]
fn dot_1124_f32_acc(xa: &[f64; 1123], m: &[f32; 1124]) -> f32 {
    let mut s = m[0];
    for i in 0..1123 {
        s = ((s as f64) + xa[i] * (m[i + 1] as f64)) as f32;
    }
    s
}

#[inline]
fn dot46(w: &[f64; 46], x: &[f64; 46]) -> f64 {
    let mut s = 0.0;
    for i in 0..46 {
        s += w[i] * x[i];
    }
    s
}

const SP2_SKILL_PARA: [f64; 25] = [
    1.0, 1.0, 1.0, 0.5, 0.75, 0.75, 1.0, 1.0, 0.75, 0.5, 1.0, 1.0, 1.0, 0.75, 1.0, 0.75, 0.2, 1.0, 0.75, 0.5, 0.3, 0.75, 0.75,
    0.3, 0.75,
];

fn build_x2(n: &NameState, x1: &[f64; 46], x2: &mut [f64; 46]) {
    x2.fill(0.0);
    x2[..8].copy_from_slice(&x1[..8]);
    let mut zd = 1.0;
    let mut kill = 1.0;
    for k in 0..16 {
        let sk = n.skill[k] as usize;
        let mut f = n.freq[k] as f64;
        if f == 0.0 {
            continue;
        }
        if sk < 25 {
            x2[sk + 8] = zd * f;
            zd *= 1.0 - f * SP2_SKILL_PARA[sk] / 128.0;
        } else if sk == 31 || sk == 32 {
            if f >= 64.0 {
                f = 64.0;
            }
            x2[sk + 8] = kill * f;
            kill *= 1.0 - f * 0.8 / 128.0;
        } else {
            x2[sk + 8] = f;
        }
    }
    if x2[37] <= 60.0 {
        x2[37] = x2[37] * x2[37] / 60.0;
    } else {
        x2[37] = x2[37] * 2.0 - 60.0;
    }
}

#[inline]
fn skill_ok_of(xp: &[f64; 46]) -> bool {
    dot46(&GATE_SK_A, xp) >= GATE_SK_TA || dot46(&GATE_SK_B, xp) >= GATE_SK_TB || dot46(&GATE_SK_C, xp) >= GATE_SK_TC
}

#[inline]
fn fam_gate_ok(m: usize, xp: &[f64; 46]) -> bool {
    let g = &FAM_GATE[m];
    if dot46(g.w1, xp) >= g.t1 {
        return true;
    }
    if let Some(w2) = g.w2
        && dot46(w2, xp) >= g.t2
    {
        return true;
    }
    false
}

#[inline]
fn fam_pass_mask(pl: &ScorePlan, xp: &[f64; 46]) -> u32 {
    let mut mk = 0u32;
    for (m, &enabled) in pl.comp.iter().enumerate() {
        if enabled && fam_gate_ok(m, xp) {
            mk |= 1u32 << m;
        }
    }
    mk
}

fn sp_eval_plan(pl: &ScorePlan, xp_x: &[f64; 46], x2: &[f64; 46], fam_mask: u32, result: &mut ScoreResult) {
    let mut a1 = [0.0f64; 1123];
    let mut a2 = [0.0f64; 1123];
    let mut have1 = false;
    let mut have2 = false;

    let clamp_round = |v: f64| -> i32 { (if v > 0.0 { v } else { 0.0 }).round() as i32 };

    for oi in 0..pl.norder {
        let m = pl.order[oi];
        if ((fam_mask >> m) & 1) == 0 {
            continue;
        }
        match m {
            M_QP => {
                if !have1 {
                    poly_1124(&mut a1, xp_x);
                    have1 = true;
                }
                let s = dot_1124_f32_acc(&a1, &MODEL_QP0);
                result.qp_reference_qp = s as i32;
                let u = xp_x[32];
                let strength = if u > 0.0 { xp_x[43] * 100.0 / u } else { 0.0 };
                result.qp_deduction = qp_shadow_deduction(u, strength);
                result.sc[m] = (result.qp_reference_qp as f64 - result.qp_deduction) as i32;
            }
            M_QD => {
                if !have1 {
                    poly_1124(&mut a1, xp_x);
                    have1 = true;
                }
                let s = dot_1124_f32_acc(&a1, &MODEL_QD0);
                result.sc[m] = s as i32;
            }
            M_PP => {
                if !have1 {
                    poly_1124(&mut a1, xp_x);
                    have1 = true;
                }
                let v = clamp_round(dot_1124_f(&a1, &MODEL_PP0));
                result.qp_reference_pp = v;
                result.sc[m] = v;
            }
            M_PD => {
                if !have1 {
                    poly_1124(&mut a1, xp_x);
                    have1 = true;
                }
                result.sc[m] = clamp_round(dot_1124_f(&a1, &MODEL_PD0));
            }
            M_CQD => {
                if !have1 {
                    poly_1124(&mut a1, xp_x);
                    have1 = true;
                }
                let c2 = dot_1124_f(&a1, &MODEL_CQD0);
                let c1 = if xp_x[32] >= 30.0 { dot_1124_f(&a1, &MODEL_CQD3) } else { 0.0 };
                let mut scq = if c1 > c2 { c1 } else { c2 };
                if scq < 0.0 {
                    scq = 0.0;
                }
                scq *= 100.0;
                result.sc[m] = scq.round() as i32;
            }
            M_CP => {
                if !have2 {
                    poly_1124(&mut a2, x2);
                    have2 = true;
                }
                let v = if x2[29] >= 25.0 { dot_1124_f(&a2, &MODEL_CP0) } else { 0.0 };
                result.sc[m] = clamp_round(v);
            }
            M_FP => {
                if !have2 {
                    poly_1124(&mut a2, x2);
                    have2 = true;
                }
                let v = if x2[29] <= 35.0 { dot_1124_f(&a2, &MODEL_FP0) } else { 0.0 };
                result.sc[m] = clamp_round(v);
            }
            M_WC => {
                if !have2 {
                    poly_1124(&mut a2, x2);
                    have2 = true;
                }
                let v = if x2[29] <= 35.0 { dot_1124_f(&a2, &MODEL_WC0) } else { 0.0 };
                result.sc[m] = clamp_round(v);
            }
            M_FS => {
                if !have2 {
                    poly_1124(&mut a2, x2);
                    have2 = true;
                }
                let v = if x2[31] * 2.0 + x2[32] + 0.01 * x2[31] * x2[19] + 0.01 * x2[31] * x2[36] >= 50.0 {
                    dot_1124_f(&a2, &MODEL_FS0)
                } else {
                    0.0
                };
                result.sc[m] = clamp_round(v);
            }
            M_PJ => {
                if !have2 {
                    poly_1124(&mut a2, x2);
                    have2 = true;
                }
                result.sc[m] = clamp_round(dot_1124_f(&a2, &MODEL_PJ0));
            }
            _ => {}
        }
        if pl.any_mode && score_normal_pass(pl, result, m) {
            break;
        }
    }
}

fn ptt_model_of(m: usize) -> Option<&'static [f32; 1124]> {
    match m {
        M_CP => Some(&MODEL_CP0),
        M_FP => Some(&MODEL_FP0),
        M_WC => Some(&MODEL_WC0),
        M_FS => Some(&MODEL_FS0),
        M_PJ => Some(&MODEL_PJ0),
        _ => None,
    }
}

fn ptt_pass(m: usize, x: &[f64; 50]) -> bool {
    match m {
        M_CP => x[29] >= 25.0,
        M_FP | M_WC => x[29] <= 35.0,
        M_FS => x[31] * 2.0 + x[32] + 0.01 * x[31] * x[19] + 0.01 * x[31] * x[36] >= 50.0,
        M_PJ => true,
        _ => false,
    }
}

fn ptt_fixed_of(nb: &[u8; M], skill: &[u8; SKILL_CNT]) -> (i32, bool, bool) {
    let mut last = -1i32;
    let mut freq14 = false;
    let mut freq15 = false;
    let a = &nb[K..];
    for (j, &sk) in skill.iter().enumerate().take(16) {
        let i = j * 4;
        let p = a[i].min(a[i + 1]).min(a[i + 2]).min(a[i + 3]);
        if p > 10 && sk < 35 {
            if sk < 25 {
                last = j as i32;
            }
            if i == 56 {
                freq14 = true;
            }
            if i == 60 {
                freq15 = true;
            }
        }
    }
    (last, freq14, freq15)
}

fn get43_from_base(
    nb: &[u8; M],
    skill: &[u8; SKILL_CNT],
    last: i32,
    freq14: bool,
    freq15: bool,
    shadowi2: f64,
    x: &mut [f64; 50],
) {
    x.fill(0.0);
    let mut bh: [u8; 10] = nb[..10].try_into().unwrap();
    sort10_net(&mut bh);
    x[0] = (154 + bh[3] as i32 + bh[4] as i32 + bh[5] as i32 + bh[6] as i32) as f64;
    x[1] = (36 + median(nb[10], nb[11], nb[12]) as i32) as f64;
    x[2] = (36 + median(nb[13], nb[14], nb[15]) as i32) as f64;
    x[3] = (36 + median(nb[16], nb[17], nb[18]) as i32) as f64;
    x[4] = (36 + median(nb[19], nb[20], nb[21]) as i32) as f64;
    x[5] = (36 + median(nb[22], nb[23], nb[24]) as i32) as f64;
    x[6] = (36 + median(nb[25], nb[26], nb[27]) as i32) as f64;
    x[7] = (36 + median(nb[28], nb[29], nb[30]) as i32) as f64;

    let a = &nb[K..];
    let mut fq = [0u8; 16];
    for j in 0..16 {
        let i = j * 4;
        let p = a[i].min(a[i + 1]).min(a[i + 2]).min(a[i + 3]);
        fq[j] = if p > 10 && skill[j] < 35 { p - 10 } else { 0 };
    }
    if last != -1 {
        fq[last as usize] <<= 1;
    }
    if freq14 && last != 14 {
        fq[14] += nb[60].min(nb[61]).min(fq[14]);
    }
    if freq15 && last != 15 {
        fq[15] += nb[62].min(nb[63]).min(fq[15]);
    }

    let mut zd = 1.0;
    let mut kill = 1.0;
    for k in 0..16 {
        let sk = skill[k] as usize;
        if sk < 25 {
            let f = fq[k] as f64;
            x[sk + 8] = zd * f;
            zd *= 1.0 - f * SP2_SKILL_PARA[sk] / 128.0;
        } else if sk == 31 || sk == 32 {
            if fq[k] >= 64 {
                fq[k] = 64;
            }
            let f = fq[k] as f64;
            x[sk + 8] = kill * f;
            kill *= 1.0 - f * 0.8 / 128.0;
        } else {
            x[sk + 8] = fq[k] as f64;
        }
    }
    if x[37] <= 60.0 {
        x[37] = x[37] * x[37] / 60.0;
    } else {
        x[37] = x[37] * 2.0 - 60.0;
    }
    x[43] = if x[32] > 0.0 { shadowi2 * x[32] / 100.0 } else { 0.0 };
    if x[42] > 0.0 {
        x[44] = 1.0;
    }
    if x[37] > 0.0 {
        x[45] = x[26];
        x[26] = 0.0;
    }
}

fn shadowi2_of(n: &NameState) -> f64 {
    let p0 = median(n.name_base[10], n.name_base[11], n.name_base[12]) as f64;
    let p1 = median(n.name_base[13], n.name_base[14], n.name_base[15]) as f64;
    let p2 = median(n.name_base[16], n.name_base[17], n.name_base[18]) as f64;
    let p3 = median(n.name_base[19], n.name_base[20], n.name_base[21]) as f64;
    let p4 = median(n.name_base[22], n.name_base[23], n.name_base[24]) as f64;
    let p5 = median(n.name_base[25], n.name_base[26], n.name_base[27]) as f64;
    let p6 = median(n.name_base[28], n.name_base[29], n.name_base[30]) as f64;
    let p7 = (154 + n.name_base[3] as i32 + n.name_base[4] as i32 + n.name_base[5] as i32 + n.name_base[6] as i32) as f64;
    p0 * 2.2 + p1 * 0.75 + p2 * 1.9 + p3 * 1.3 + p4 * 0.6 + p5 * 1.2 - p6 * 1.8 + p7 * 1.0
}

fn ptt_score_max(m: usize, nb: &[u8; M], skill: &[u8; SKILL_CNT], last: i32, freq14: bool, freq15: bool, shadowi2: f64) -> i32 {
    let Some(w) = ptt_model_of(m) else {
        return 0;
    };
    let mut x = [0.0f64; 50];
    get43_from_base(nb, skill, last, freq14, freq15, shadowi2, &mut x);
    let mut xa = [0.0f64; 1123];
    let mut xc = [0.0f64; 50];
    poly_1124(&mut xa, &x);
    let mut best = dot_1124_f(&xa, w);
    if ptt_pass(m, &x) {
        xc = x;
        let mut j = 7usize;
        if nb[8] < nb[j] {
            j = 8;
        }
        if nb[9] < nb[j] {
            j = 9;
        }
        let mut bh: [u8; 10] = nb[..10].try_into().unwrap();
        bh[j] = 63;
        sort10_net(&mut bh);
        xc[0] = (154 + bh[3] as i32 + bh[4] as i32 + bh[5] as i32 + bh[6] as i32) as f64;
        poly_1124(&mut xa, &xc);
        let s = dot_1124_f(&xa, w);
        if s > best {
            best = s;
        }
        for t in 1..8 {
            xc = x;
            let idx = 7 + t * 3;
            let mx = nb[idx].max(nb[idx + 1]).max(nb[idx + 2]);
            xc[t] = (36 + mx as i32) as f64;
            poly_1124(&mut xa, &xc);
            let s = dot_1124_f(&xa, w);
            if s > best {
                best = s;
            }
        }
    }
    for i in -2i32..16 {
        let j = if i < 0 {
            let base = (64 + i * 2) as usize;
            if nb[base] < nb[base + 1] { base } else { base + 1 }
        } else {
            let base = (64 + i * 4) as usize;
            let mut j = base;
            if nb[base + 1] < nb[j] {
                j = base + 1;
            }
            if nb[base + 2] < nb[j] {
                j = base + 2;
            }
            if nb[base + 3] < nb[j] {
                j = base + 3;
            }
            j
        };
        if nb[j] >= 63 {
            continue;
        }
        let mut nb2 = *nb;
        nb2[j] = 63;
        get43_from_base(&nb2, skill, last, freq14, freq15, shadowi2, &mut xc);
        if ptt_pass(m, &xc) {
            poly_1124(&mut xa, &xc);
            let s = dot_1124_f(&xa, w);
            if s > best {
                best = s;
            }
        }
    }
    best.round() as i32
}

pub fn score_full(
    name_buf: &[u8; NAME_LIMIT + 1],
    name_len: usize,
    name_obj: &mut NameState,
    pl: &ScorePlan,
) -> (ScoreResult, u8) {
    let mut result = ScoreResult::default();

    // Step 1: 加载名字，提取属性
    name_obj.load_name(name_buf);

    // Step 2: Q 门控
    let mut prop = [0i32; 8];
    let mut prop7 = [0i32; 7];
    let lvl = gate_level_with_props(&name_obj.name_base, &mut prop7);
    prop[..7].copy_from_slice(&prop7);
    if lvl == 0 {
        result.flag = false;
        return (result, 0);
    }
    if name_obj.v < 250 {
        let mut head: [u8; 10] = name_obj.name_base[..10].try_into().unwrap();
        sort10_net(&mut head);
        name_obj.name_base[..10].copy_from_slice(&head);
    }
    prop[7] = 154
        + name_obj.name_base[3] as i32
        + name_obj.name_base[4] as i32
        + name_obj.name_base[5] as i32
        + name_obj.name_base[6] as i32;
    let v_val = name_obj.v;

    // Step 3: 技能分布
    name_obj.calc_skills();
    for k in 0..16 {
        result.skills[k] = name_obj.skill[k] as i32;
        result.freqs[k] = name_obj.freq[k] as i32;
        if name_obj.skill[k] == 24 {
            result.illusion_freq = name_obj.freq[k] as i32;
        }
    }

    // Step 3b: ptt 预处理
    let ptt_any = (0..FAMILIES).any(|m| pl.comp[m] && pl.pttv[m] > 0);
    let mut ptt_nb = [0u8; M];
    let mut ptt_last = -1i32;
    let mut ptt_f14 = false;
    let mut ptt_f15 = false;
    if ptt_any {
        ptt_nb = name_obj.name_base;
        (ptt_last, ptt_f14, ptt_f15) = ptt_fixed_of(&ptt_nb, &name_obj.skill);
    }

    // Step 4: 构建 46 维特征向量 xp_x
    let mut xp_x = [0.0f64; 46];
    for j in 0..7 {
        prop[j] += 36;
        result.props[j] = prop[j];
        xp_x[j + 1] = prop[j] as f64;
    }
    xp_x[0] = prop[7] as f64;
    result.props[7] = prop[7];

    let mut zd = 1.0;
    let mut kill = 1.0;
    for k in 0..16 {
        let sk = name_obj.skill[k] as usize;
        let f = name_obj.freq[k] as f64;
        if f == 0.0 {
            continue;
        }
        if sk == 9 || sk == 16 {
            xp_x[sk + 8] = zd * f;
            zd *= 1.0 - f * 0.30 / 128.0;
        } else if sk == 18 {
            xp_x[sk + 8] = zd * f;
            zd *= 1.0 - f * 0.35 / 128.0;
        } else if sk == 19 || sk == 23 {
            xp_x[sk + 8] = zd * f;
            zd *= 1.0 - f * 0.60 / 128.0;
        } else if sk == 20 || sk == 22 {
            xp_x[sk + 8] = zd * f;
            zd *= 1.0 - f * 0.70 / 128.0;
        } else if sk < 25 {
            xp_x[sk + 8] = zd * f;
            zd *= 1.0 - f * 1.00 / 128.0;
        } else if sk == 31 || sk == 32 {
            xp_x[sk + 8] = kill * f;
            kill *= 1.0 - f * 1.00 / 128.0;
        } else {
            xp_x[sk + 8] = f;
        }
    }

    if xp_x[37] <= 70.0 {
        xp_x[37] = xp_x[37] * xp_x[37] / 70.0;
    } else {
        xp_x[37] = xp_x[37] * 2.0 - 70.0;
    }

    // Step 4b: SP2 语义向量 x2
    let need_sp2 = pl.comp[M_CP] || pl.comp[M_FP] || pl.comp[M_WC] || pl.comp[M_FS] || pl.comp[M_PJ];
    let mut x2 = [0.0f64; 46];
    if need_sp2 {
        build_x2(name_obj, &xp_x, &mut x2);
    }

    // Step 5: 暗影二段评分
    let mut ptt_shadowi2 = 0.0;
    let mut ptt_shadow_loaded = false;
    let load_shadow_name = |name_obj: &mut NameState| {
        let mut shadow_name = [0u8; 260];
        shadow_name[..name_len].copy_from_slice(&name_buf[..name_len]);
        shadow_name[name_len..name_len + 7].copy_from_slice(b"?shadow");
        name_obj.loading_name(&shadow_name[..name_len + 7]);
    };
    if xp_x[32] > 0.0 || x2[32] > 0.0 {
        load_shadow_name(name_obj);
        let sprop = [
            median(name_obj.name_base[10], name_obj.name_base[11], name_obj.name_base[12]) as f64,
            median(name_obj.name_base[13], name_obj.name_base[14], name_obj.name_base[15]) as f64,
            median(name_obj.name_base[16], name_obj.name_base[17], name_obj.name_base[18]) as f64,
            median(name_obj.name_base[19], name_obj.name_base[20], name_obj.name_base[21]) as f64,
            median(name_obj.name_base[22], name_obj.name_base[23], name_obj.name_base[24]) as f64,
            median(name_obj.name_base[25], name_obj.name_base[26], name_obj.name_base[27]) as f64,
            median(name_obj.name_base[28], name_obj.name_base[29], name_obj.name_base[30]) as f64,
            (154 + name_obj.name_base[3] as i32
                + name_obj.name_base[4] as i32
                + name_obj.name_base[5] as i32
                + name_obj.name_base[6] as i32) as f64,
        ];
        let shadowi = sprop[0] * 2.8 + sprop[1] * 0.6 + sprop[2] * 2.5 + sprop[3] * 1.2 + sprop[4] * 1.0 + sprop[5] * 1.0
            - sprop[6] * 1.2
            + sprop[7] * 0.8;
        result.illusion_effective = xp_x[32];
        result.shadow_strength = shadowi;
        let shadowi2 = sprop[0] * 2.2 + sprop[1] * 0.75 + sprop[2] * 1.9 + sprop[3] * 1.3 + sprop[4] * 0.6 + sprop[5] * 1.2
            - sprop[6] * 1.8
            + sprop[7] * 1.0;
        xp_x[43] = if xp_x[32] > 0.0 { shadowi * xp_x[32] / 100.0 } else { 0.0 };
        x2[43] = if x2[32] > 0.0 { shadowi2 * x2[32] / 100.0 } else { 0.0 };
        ptt_shadowi2 = shadowi2;
        ptt_shadow_loaded = true;
    }

    if xp_x[42] > 0.0 {
        xp_x[44] = 1.0;
    }
    if x2[42] > 0.0 {
        x2[44] = 1.0;
    }
    if xp_x[37] > 0.0 {
        xp_x[45] = xp_x[26];
        xp_x[26] = 0.0;
    }
    if x2[37] > 0.0 {
        x2[45] = x2[26];
        x2[26] = 0.0;
    }

    // Step 5b: 二级门 + 每族一阶预筛
    if lvl == 1 && !skill_ok_of(&xp_x) {
        result.flag = false;
        return (result, lvl);
    }
    let fam_mask = fam_pass_mask(pl, &xp_x);

    // Step 6: 逐族打分
    result.sum = v_val + 36 * 7;
    result.flag = true;
    sp_eval_plan(pl, &xp_x, &x2, fam_mask, &mut result);
    result.xp = result.sc[M_QP];
    result.xd = result.sc[M_QD];

    // Step 7: ptt
    if ptt_any {
        let any_normal_pass = (0..FAMILIES).any(|m| score_normal_pass(pl, &result, m));
        if !any_normal_pass {
            if !ptt_shadow_loaded {
                load_shadow_name(name_obj);
                ptt_shadowi2 = shadowi2_of(name_obj);
            }
            for m in 0..FAMILIES {
                if ((fam_mask >> m) & 1) == 0 || pl.pttv[m] <= 0 {
                    continue;
                }
                if pl.minv[m] > 0 && result.sc[m] >= pl.minv[m] {
                    continue;
                }
                result.sc_max[m] = ptt_score_max(m, &ptt_nb, &name_obj.skill, ptt_last, ptt_f14, ptt_f15, ptt_shadowi2);
            }
        }
    }

    (result, lvl)
}

pub fn selection(rules: &Rules, r: &ScoreResult) -> Flags {
    if !r.flag {
        return Flags::default();
    }
    let mut keep = rules.any_gate == 0;
    let mut ptt = false;
    for m in 0..FAMILIES {
        if rules.enabled[m] == 0 {
            continue;
        }
        if rules.minimum[m] > 0 && r.sc[m] >= rules.minimum[m] {
            keep = true;
        }
        if rules.potential[m] > 0 && r.sc_max[m] >= rules.potential[m] {
            keep = true;
        }
        if r.sc_max[m] != 0 {
            ptt = true;
        }
    }
    let mut blue = false;
    if rules.collect_mode != 0 {
        let hp = r.props[7];
        let mut hl = r.props[0];
        for &prop in r.props[1..7].iter() {
            if prop < hl {
                hl = prop;
            }
        }
        if rules.collect_mode == 1 {
            blue = r.sum >= 777 || r.sum * 3 - hp >= 2000 || (hp == 398 && r.sum >= 741) || hl >= 93;
        } else {
            blue =
                r.sum >= rules.eight || r.sum - hp / 3 >= rules.seven || (hp == 398 && r.sum >= rules.hp398) || hl >= rules.floor;
        }
    }
    Flags { keep, blue, ptt }
}

pub fn wire(index: u32, f: Flags, r: &ScoreResult) -> Record {
    Record {
        index,
        passed: r.flag,
        keep: f.keep,
        blue: f.blue,
        ptt: f.ptt,
        xp: r.xp,
        xd: r.xd,
        sum: r.sum,
        tag: r.flag3,
        shadow: r.shadow,
        illusion: r.illusion_freq,
        pp_ref: r.qp_reference_pp,
        qp_ref: r.qp_reference_qp,
        scores: r.sc,
        potential: r.sc_max,
        props: r.props,
        ids: r.skills,
        freqs: r.freqs,
        effective: r.illusion_effective,
        strength: r.shadow_strength,
        deduction: r.qp_deduction,
    }
}
