import sys; sys.path.insert(0, 'D:/avx2_opt')
import time, traceback
from optimizer.heuristic_search import HeuristicSearcher

src = open('D:/precious_speed/dec_best/add_opt.cpp').read()
INPUT = 'D:/avx2_opt/vm_dec_big.in'
log = open('D:/avx2_opt/hs_diag2.log', 'w')
def L(*a):
    log.write(' '.join(str(x) for x in a) + '\n'); log.flush()

t0 = time.time()
try:
    L('init ok')
    hs = HeuristicSearcher(target_arch='znver3', remote=True, verbose=False, seed=7, k_call=1)
    L('constructed')
    base_ir, base_hot = hs._ir(src, INPUT, "hs_base")
    L('baseline_ir=', base_ir)
    L('ctx=', base_hot)
    L('hotspots=', (base_hot or {}).get('hotspots'))
    # 测 3 个针对 hot_fn 的变异是否真改写
    for nm in ['always_inline', 'restrict', 'pragma_target', 'prefetch']:
        from optimizer.mutators import ALL_MUTATORS
        c, note, risk = ALL_MUTATORS[nm](src, hs.rng, base_hot or {})
        L(f'  {nm}: changed={c!=src} note={note} risk={risk}')
    L('DONE')
except Exception as e:
    L('EXC: ' + traceback.format_exc())
L('time %.1fs' % (time.time()-t0))
log.close()
