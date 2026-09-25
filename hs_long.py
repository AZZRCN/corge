import sys; sys.path.insert(0, 'D:/avx2_opt')
import json, time, traceback
from optimizer.heuristic_search import HeuristicSearcher

src = open('D:/precious_speed/dec_best/add_opt.cpp').read()
INPUT = 'D:/avx2_opt/vm_dec_big.in'
log = open('D:/avx2_opt/hs_long.log', 'w')
def L(*a):
    log.write(' '.join(str(x) for x in a) + '\n'); log.flush()
t0 = time.time()
try:
    hs = HeuristicSearcher(target_arch='znver3', remote=True, verbose=False, seed=11, k_call=2)
    L('start long search seed=11')
    res = hs.run(src, INPUT, generations=8, lambda_=10, max_mut=3)
    L('baseline_ir=', res['baseline_ir'], 'final_ir=', res['final_ir'])
    L('rounds:')
    for r in res['rounds']:
        L('  ', r.get('gen'), r.get('improved'), r.get('ir'), r.get('delta_pct'), r.get('mutations'))
    open('D:/avx2_opt/work_hs_dec_long.cpp','w').write(res['best_src'])
    L('wrote work_hs_dec_long.cpp')
    L('DONE')
except Exception as e:
    L('EXC: ' + traceback.format_exc())
L('time %.1fs' % (time.time()-t0))
log.close()
