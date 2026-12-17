def create_config_dico(cfg):
    """
    Given a multi-level dictionary of config, returns a single-level dictionary of config.
    """
    dico = {'project_name': cfg['project_name'],
            'dataset': cfg['dataset'],
            'num_trials': cfg['num_trials'],
            'num_workers': cfg['num_workers'],
            'is_using_wandb': cfg['is_using_wandb'],

            'n': cfg['model']['n'],
            'prior': cfg['model']['prior'],
            'pred': cfg['model']['pred'],
            'samples_prop': cfg['model']['samples_prop'],
            'max_tree_depth': cfg['model']['max_tree_depth'],
            'output': cfg['model']['output'],

            'seed': cfg['training']['seed'],
            'lr': cfg['training']['lr'],
            'batch_size': cfg['training']['batch_size'],
            'num_epochs': cfg['training']['num_epochs'],
            'risk': cfg['training']['risk'],
            'distribution': cfg['training']['distribution'],
            'rand_N': cfg['training']['rand_N'],
            'normalize_data': cfg['training']['normalize_data'],

            'delta': cfg['bound']['delta'],
            'type':  cfg['bound']['type']}
    return dico

def create_run_name(config, seed):
    """
    Given a dictionary of config, returns a run name.
    """
    return 'dataset=' + config['dataset'] + '_distr=' + config['distribution'] + '_risk=' + config['risk'] + \
        '_pred-type=' + config['pred'] + '_output=' + \
        str(config['output']) + '_prior=' + str(config['prior']) + '_seed=' + str(seed)