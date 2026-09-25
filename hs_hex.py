import sys; sys.path.insert(0, 'D:/avx2_opt')
import time, traceback
from optimizer.heuristic_search import HeuristicSearcher

src = open('D:/precious_speed/393027_opt.cpp').read()
INPUT = 'D:/avx2_opt/vm_hex_big.in'
log = open('D:/avx2_opt/hs_hex.log', 'w')
def L(*a):
    log.write(' '.join(str(x) for x in a) + '\n'); log.flush()
t0 = time.time()
try:
    hs = HeuristicSearcher(target_arch='znver3', remote=True, verbose=False, seed=11, k_call=2)
    base_ir, base_hot = hs._ir(src, INPUT, "hs_base")
    L('baseline_ir=', base_ir)
    L('hot_fn_rank=', (base_hot or {}).get('hot_fn_rank'))
    res = hs.run(src, INPUT, generations=6, lambda_=10, max_mut=3)
    L('final_ir=', res['final_ir'], 'baseline_ir=', res['baseline_ir'])
    for r in res['rounds']:
        L('  ', r.get('gen'), r.get('improved'), r.get('ir'), r.get('delta_pct'), r.get('mutations'))
    open('D:/avx2_opt/work_hs_hex_best.cpp','w').write(res['best_src'])
    L('wrote work_hs_hex_best.cpp')
    L('DONE')
except Exception as e:
    L('EXC: ' + traceback.format_exc())
L('time %.1fs' % (time.time()-t0))
log.close()
