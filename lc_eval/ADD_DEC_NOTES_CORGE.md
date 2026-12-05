# ADD_DEC 长行路径：CORGE 搜索（2026-12-05 深夜，负结果）

## 1. 靶子修复：bug 在**测试输入**，不在代码
ASan 定位：`formatLimbs` 里 `outTable.t[r[i]]` 越界读 → `r[i] ≥ 10000`。
插桩打印后看到 `LINE isp=731 inl=0` —— **输入文件是 CRLF**（Windows 文本模式 `open(...,'w')` 把 `\n` 写成 `\r\n`），
harness 的 `while (*e != '\n')` 在 `\r\n` 处把"行"读成空行，于是把符号/空格当成数字解析。

**修法**：输入文件用**二进制模式**写（LF only）。修完后靶子在大输入上全部逐字节正确：
| 输入 | 结果 |
|---|---|
| 1000 位 × 5 行 | **AC 5/5** |
| 50000 位 × 3 行 | **AC 3/3** |
| 2000000 位 × 1 行 | **AC 1/1** |

靶子：`E:\lc_boost\work\longpath_target.cpp`（5.1KB）—— 抽出 v10 的
`parseLimbs / cmpLimbs / addLimbs / subLimbs / formatLimbs` + 40KB 表，main 只走长行（limb 进位链）。
可复用。

## 2. CORGE 跑满 8 代：**0 命中**
```
[hs] baseline Ir=235683
[hs-wait] 链型=['alu_serial','load_use'] vec_blocked=True
=== gen 1 === child1: VM bytecmp FAIL (always_inline / simd_scan: no while(*p OP c)++p pattern)
              child4: VM bytecmp FAIL (simd_widen: no carry/borrow limb loop matched / pragma_target)
=== gen 2 === child0: FAIL (pragma_target / recip_div: const out of range)
              child4: FAIL (always_inline / prefetch)
=== gen 3 === child0/2: FAIL (restrict(parseLimbs))
3 代无改进，收敛。
final Ir 235659  delta -0.01%
```
**6 个变异候选全部被 VM 逐字节对比淘汰，8 代（实际 3 代收敛）零改进。**

原因很具体：CORGE 的 mutator 是**按代码形状正则匹配**的，而这条路径的形状和它的 pattern 不吻合：
- `simd_scan`：找 `while(*p OP c)++p` 形式 → 我们的扫描是 `scanSpace()` 里的 `vpmaxub+vpcmpgtb` 循环，**没匹配上**
- `simd_widen`：找 "carry/borrow limb loop" → 我们的 `addLimbs/subLimbs` 是 `s = a[i]+b[i]+c; cy = s>=10000; r[i]=s-cy*10000`，**没匹配上**
- `pragma_target(avx2, parseLimbs)`：它给 parseLimbs 套了错误的 target 串
- `restrict(parseLimbs)`：唯一真正改到代码的，但 VM bytecmp FAIL 被淘汰

## 3. 结论
- **CORGE 在这条长行路径上 0 命中**（8 代、6 候选、全部被正确性淘汰）——按判据是确定的负结果。
- 靶子是好的（大输入已验证），失败原因是 **mutator 形状不匹配**，不是"没有优化空间"。
  若要再试，应该先按 CORGE 的 pattern 改写成 `while(*p OP c)++p` 形式的扫描循环
  （或给 `addLimbs` 用 `carry/borrow limb loop` 的命名/写法），再喂一次。
- 交付仍为 `deliver/ADD_DEC_v10.cpp`（未变）。

## 附：今晚 ADD_DEC 的两个"已证明"结论
1. **查表（1 条 load）是 4 位→4 ASCII 的 Pareto 最优**（超优化器穷举：45 个精确解全是它的包装）。
2. **判题机 (Zen 3) 无 AVX-512**：`-march=znver3` 不定义任何 AVX512 宏、不发 zmm；
   本 VM (i7-11370H) 有 AVX-512，**绝不能拿 `-march=native` 的本地数字外推**。
