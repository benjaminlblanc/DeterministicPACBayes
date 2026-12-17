name=DeterministicPACBayes
wandb=True
prd=RandomForests
n=100
trials=5
seed=541944

for d in FASHION MNIST PENDIGITS PROTEIN SENSORLESS
do
  r=FO
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=categorical model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed model.output=class model.max_tree_depth=None
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=dirichlet model.prior=1 training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed model.output=class model.max_tree_depth=None
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=dirichlet model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed model.output=class model.max_tree_depth=None
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.01 training.distribution=gaussian model.prior=0 training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed model.output=class model.max_tree_depth=None
  #python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.01 training.distribution=gaussian model.prior=0 training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed model.output=proba model.max_tree_depth=8
  #TODO model.output=proba is unstable.

  r=SO
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=categorical model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed model.output=class model.max_tree_depth=None

  r=Bin
  for r_N in 10 100
  do
    python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=categorical model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.rand_N=$r_N training.seed=$seed model.output=class model.max_tree_depth=None
  done

  r=VCdim
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=categorical model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed model.output=class model.max_tree_depth=None
done