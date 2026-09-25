import sys; sys.path.insert(0, 'D:/avx2_opt')
import time, traceback
from optimizer.heuristic_search import HeuristicSearcher
src = open('D:/precious_speed/dec_best/add_opt.cpp').read()
log = open('D:/avx2_opt/hs_debug3.log', 'w')
def L(*a):
    log.write(' '.join(str(x) for x in a) + '\n'); log.flush()
t0 = time.time()
try:
    L('init ok')
    hs = HeuristicSearcher(target_arch='znver3', remote=True, verbose=False, seed=7)
    L('constructed')
    res = hs.run(src, 'D:/avx2_opt/vm_dec_big.in', generations=4, lambda_=6, max_mut=3)
    L('DONE baseline_ir=', res['baseline_ir'], 'final_ir=', res['final_ir'])
    for r in res['rounds']:
        L('  round', r.get('gen'), 'improved=', r.get('improved'), 'ir=', r.get('ir'))
    import json
    json.dump(res, open('D:/avx2_opt/work_hs_dec_remote.json','w'), indent=2, default=str)
except Exception as e:
    L('EXC: ' + traceback.format_exc())
L('time %.1fs' % (time.time()-t0))
log.close()
