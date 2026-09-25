import sys; sys.path.insert(0, 'D:/avx2_opt')
import time, traceback
from optimizer.heuristic_search import HeuristicSearcher
src = open('D:/precious_speed/dec_best/add_opt.cpp').read()
log = open('D:/avx2_opt/hs_debug.log', 'w')
def L(*a):
    log.write(' '.join(str(x) for x in a) + '\n'); log.flush()
t0 = time.time()
try:
    L('init...')
    hs = HeuristicSearcher(target_arch='znver3', remote=True, verbose=False, seed=7)
    L('baseline ir collecting...')
    base_ir, base_ctx = hs._ir(src, 'D:/avx2_opt/vm_dec_big.in', 'hs_base')
    L('baseline_ir=', base_ir, 'ctx_keys=', list(base_ctx.keys()) if base_ctx else None)
    L('scan_ptr=', base_ctx.get('scan_ptr') if base_ctx else None)
    res = hs.run(src, 'D:/avx2_opt/vm_dec_big.in', generations=2, lambda_=3, max_mut=2)
    L('DONE baseline_ir=', res['baseline_ir'], 'final_ir=', res['final_ir'])
except Exception as e:
    L('EXC: ' + traceback.format_exc())
L('time %.1fs' % (time.time()-t0))
log.close()
