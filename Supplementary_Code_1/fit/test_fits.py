"""Three-parameter implementation checks. No patient files required. Does not attempt to regenerate Table S13."""
import hashlib, sys, zipfile, math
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
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='3d102c3b1600b2cbf7eb912fcb7c3a55a807ada1b478f340aa83d3a33ec00d8f'
    # Only the reviewed numerical functions are executed. No package runner is started.
    import ast
    with zipfile.ZipFile(archive) as z:
        tree=ast.parse(z.read('Current_analysis_code/fitting_core.py'))
    tree.body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)) or
               isinstance(n,ast.FunctionDef) and n.name in ('shape','fit_simple')]
    old={}
    exec(compile(tree,'original_kernel','exec'),old)
    try:
        old['fit_simple'](np.arange(30,dtype=float),'F3')
    except ValueError as e:
        assert 'unpack' in str(e)
        print('Original F3 failure reproduced:',str(e))
    else:
        raise AssertionError('Original F3 unexpectedly ran')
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
            altered=expected.copy()
            altered[~mask]=1e8
            np.testing.assert_array_equal(refit_observed(altered,mask,'F3')[0],q)
            check+=1
            for power in (1.,2.5):
                signal=b*(1.-np.exp(-(np.maximum(t-offset,0)/k)**power))+rng.normal(0,.005,len(t))
                pre=old['fit_simple'](signal,'F4')
                post=fit_simple(signal,'F4')
                np.testing.assert_array_equal(pre['q'],post['q'])
                for key in ['SSE','MSE','MAE','R2','selected_start','selected_converged']:
                    assert pre[key]==post[key]
                assert np.isfinite(fit_simple(signal,'F3')['q']).all()
    print('F3 analytic recovery and masked-tail invariance:',check)
    print('Noisy F4 reference comparisons, identical parameters and fit metrics:',2*check)
if __name__=='__main__':
    run(Path(sys.argv[1]))
