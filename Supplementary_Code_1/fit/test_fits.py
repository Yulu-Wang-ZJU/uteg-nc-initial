"""Synthetic EXP3 recovery and EXP4 consistency across both supplied kernels."""
import hashlib, sys, zipfile
from pathlib import Path
import numpy as np
from fitting_core import fit_simple, shape

def refit_observed(signal, mask, family):
    u = np.asarray(signal, float)
    m = np.asarray(mask, bool)
    if u.ndim != 1 or u.shape != m.shape or not m.any() or not np.array_equal(m,np.arange(len(m))<m.sum()):
        raise ValueError('A contiguous prefix of observed samples is required')
    raw = u[m]
    if len(raw)<11 or not np.isfinite(raw).all() or np.max(abs(raw))<=0:
        raise ValueError('Invalid observed values')
    scale = np.max(abs(raw))
    result=fit_simple(raw/scale, family)
    q=result['q'].copy()
    q[1]*=scale
    return q, result['R2']

def run(archive):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    # Verify the numerical module independently of ZIP timestamps and compression.
    import ast
    with zipfile.ZipFile(archive) as z:
        source=z.read('Current_analysis_code/fitting_core.py')
    if hashlib.sha256(source).hexdigest()!='1271c62bd4baba17cbdff02aca8c7fffcaafcae56a02d34f35782eba48038b73':
        raise ValueError('Unexpected primary fitting_core.py')
    tree=ast.parse(source)
    tree.body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)) or
               isinstance(n,ast.FunctionDef) and n.name in ('shape','fit_simple')]
    primary={}
    exec(compile(tree,'primary_kernel','exec'),primary)
    rng=np.random.default_rng(1547)
    check=0
    for length in (300,600,900):
        t=np.arange(1.,length+1.)
        for offset,b,k in [(15.,2.25,87.),(58.,1.9,160.),(103.,2.82,216.)]:
            expected=b*(1-np.exp(-np.maximum(t-offset,0)/k))
            np.testing.assert_allclose(shape([offset,b,k],t,'F3'),expected,atol=2.e-12)
            np.testing.assert_array_equal(shape([offset,b,k],t,'F3'),shape([offset,b,k,1.],t,'F4'))
            mask=np.arange(length)<length-9
            q,r2=refit_observed(expected,mask,'F3')
            np.testing.assert_allclose(q,[offset,b,k],rtol=5e-6,atol=2e-5)
            assert r2>0.99999999
            result=primary['fit_simple'](expected,'F3')
            np.testing.assert_allclose(result['q'],[offset,b,k],rtol=5e-6,atol=2e-5)
            assert result['R2']>0.99999999
            altered=expected.copy()
            altered[~mask]=1e8
            np.testing.assert_array_equal(refit_observed(altered,mask,'F3')[0],q)
            check+=1
            for power in (1.,2.5):
                signal=b*(1.-np.exp(-(np.maximum(t-offset,0)/k)**power))+rng.normal(0,.005,len(t))
                pre=primary['fit_simple'](signal,'F4')
                post=fit_simple(signal,'F4')
                np.testing.assert_array_equal(pre['q'],post['q'])
                # Also recover the known F4 parameters from a noiseless signal.
                clean=b*(1.-np.exp(-(np.maximum(t-offset,0)/k)**power))
                ref=primary['fit_simple'](clean,'F4')
                np.testing.assert_allclose(ref['q'],[offset,b,k,power],rtol=5e-6,atol=2e-5)
                assert ref['R2']>0.99999999
                for key in ['SSE','MSE','MAE','R2','selected_start','selected_converged']:
                    assert pre[key]==post[key]
                assert np.isfinite(fit_simple(signal,'F3')['q']).all()
    print('F3 analytic recovery and masked-tail invariance:',check)
    print('F4 analytic recovery and paired noisy-signal comparisons:',2*check)
if __name__=='__main__':
    run(Path(sys.argv[1]))
