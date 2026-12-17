name=DeterministicPACBayes
wandb=True
prd=RandomForests  # binary datasets; the base classifiers are now the trees of a single random forest
n=100
trials=1
seed=541944

for d in HABER MUSH PHIS SVMGUIDE TTT
do
  r=FO
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=categorical model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=dirichlet model.prior=1 training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=dirichlet model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.01 training.distribution=gaussian model.prior=0 training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed

  r=SO
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=categorical model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.01 training.distribution=gaussian model.prior=0 training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed

  r=Bin
  for r_N in 10  100
  do
    python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=categorical model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.rand_N=$r_N training.seed=$seed
    python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.01 training.distribution=gaussian model.prior=0 training.risk=$r model.pred=$prd is_using_wandb=$wandb training.rand_N=$r_N training.seed=$seed
  done

  r=Cbound
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=categorical model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed

  r=VCdim
  python3 training.py project_name=$name num_trials=$trials dataset=$d model.n=$n training.lr=0.1 training.distribution=categorical model.prior=adjusted training.risk=$r model.pred=$prd is_using_wandb=$wandb training.seed=$seed
done