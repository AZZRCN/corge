import sys; sys.path.insert(0, 'D:/avx2_opt')
import time, traceback, json
from optimizer.heuristic_search import HeuristicSearcher

src = open('D:/precious_speed/dec_best/add_opt.cpp').read()
INPUT = 'D:/avx2_opt/vm_dec_big.in'
log = open('D:/avx2_opt/hs_diag.log', 'w')
def L(*a):
    log.write(' '.join(str(x) for x in a) + '\n'); log.flush()

t0 = time.time()
try:
    L('init ok')
    hs = HeuristicSearcher(target_arch='znver3', remote=True, verbose=False,
                           seed=7, k_call=1)
    L('constructed')
    # 手动跑一轮诊断（不依赖 run 的 verbose），逐子代记录
    base_ir, base_hot = hs._ir(src, INPUT, "hs_base")
    L('baseline_ir=', base_ir)
    if base_ir == 0:
        L('ERR: baseline Ir=0, abort')
    else:
        cur_src = src
        cur_ir = base_ir
        cur_hot = base_hot
        GEN = 3
        LAM = 6
        for gen in range(GEN):
            L(f'--- gen {gen+1} ---')
            compiled = []
            for li in range(LAM):
                k = hs.rng.randint(1, 3)
                cand_src, notes = hs._mutate(cur_src, cur_hot, k)
                if cand_src == cur_src:
                    L(f'  child {li}: no-op'); continue
                cand_exe = hs._compile(cand_src, f"g{gen}_c{li}")
                if not cand_exe:
                    L(f'  child {li}: COMPILE FAIL ({", ".join(notes)})'); continue
                ref_exe = hs._compile(cur_src, f"g{gen}_ref")
                if not ref_exe:
                    L(f'  child {li}: ref compile fail'); continue
                gres = __import__('profiler.gate', fromlist=['gate']).gate(ref_exe, cand_exe, INPUT)
                if not gres['passed']:
                    L(f'  child {li}: BYTECMP FAIL ({gres.get("failures",1)} diff) ({", ".join(notes)})'); continue
                compiled.append((cand_src, notes, li))
                L(f'  child {li}: BYTECMP PASS ({", ".join(notes)})')
            if not compiled:
                L(f'  gen {gen+1}: no candidate, stop'); break
            # 取最高风险子代跑 callgrind
            compiled.sort(key=lambda c: sum(1 for n in c[1] if 'high' in n), reverse=True)
            cand_src, notes, li = compiled[0]
            tag = f"g{gen}_ir0"
            cand_ir, cand_hot = hs._ir(cand_src, INPUT, tag)
            if cand_ir == 0:
                L(f'  {tag}: Ir=0 (no feedback)')
            else:
                delta = (cand_ir - cur_ir) / cur_ir * 100.0
                L(f'  {tag}: Ir={cand_ir} delta={delta:+.2f}%')
                if cand_ir < cur_ir:
                    cur_src, cur_ir, cur_hot = cand_src, cand_ir, cand_hot
                    L(f'  ACCEPTED as new best')
        L(f'FINAL cur_ir={cur_ir} (base={base_ir})')
        open('D:/avx2_opt/work_hs_dec_best.cpp','w').write(cur_src)
        L('wrote work_hs_dec_best.cpp')
    L('DONE')
except Exception as e:
    L('EXC: ' + traceback.format_exc())
L('time %.1fs' % (time.time()-t0))
log.close()
