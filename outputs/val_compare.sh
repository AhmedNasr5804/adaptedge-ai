cd /e/src/AdaptEdge
for v in v1 v2; do
  if [ $v = v1 ]; then PD=outputs/predictors; PO=outputs/policy; else PD=outputs/predictors_v2; PO=outputs/policy_v2; fi
  .venv/Scripts/python.exe -c "
from pathlib import Path
from adaptedge.evaluate import run_test_eval
from adaptedge.profile import LOADS
from adaptedge.common import OUT
run_test_eval(conditions=['clean','dark40','blur3','noise30','jpeg20','blur2_dark40','noise30_jpeg40'], loads={k:LOADS[k] for k in ['idle','heavy']},
  deadlines=[50,150], threads=2, limit=None, split='val', out_dir=OUT/'val_eval_$v', policy_dir=Path('$PO'), pred_dir=Path('$PD'))
print('done $v')
" 2>&1 | grep -v -i "warn\|nanquantile"
done
