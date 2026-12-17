import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

def csv_to_latex(file_name, hyperparameters, type, show):
    """
    Generates a latex result table, given a csv file containing the result, imported from WandB.
    """
    if type == 'regular':
        numerical_results = ['test-error_finetune', 'test-error']  # Do not change that order
        metrics = ['part_bnd_tnd', 'deterministic_bound']
        last_distinctions = ['pred', 'dataset', 'risk']  # Do not change that order
    elif type == 'distributions_all':
        numerical_results = []  # Do not change that order
        metrics = ['part_bnd_tnd', 'deterministic_bound']
        last_distinctions = ['pred', 'dataset', 'risk']  # Do not change that order
    elif type == 'heuristics':
        numerical_results = ['part_bnd', 'part_bnd_tnd_one', 'part_bnd_tnd_two', 'test-error', 'test-error_finetune_one',
                             'test-error_finetune_two', 'test-error_finetune']  # Do not change that order
        metrics = ['part_bnd_tnd']
        last_distinctions = ['pred', 'dataset', 'distribution']  # Do not change that order
    elif type == 'error_min':
        numerical_results = ['test-error_finetune', 'part_bnd_tnd']  # Do not change that order
        metrics = ['train-error', 'deterministic_bound']
        last_distinctions = ['pred', 'dataset', 'risk']  # Do not change that order
    elif type == 'distributions':
        numerical_results = ['test-error_finetune', 'test-error']  # Do not change that order
        metrics = ['part_bnd_tnd']
        last_distinctions = ['pred', 'dataset', 'distribution']  # Do not change that order
    else:
        assert False

    # We first import the data
    try:
        with open(file_name, 'r') as det_ :
            det = [line.replace('"', '').replace('\n', '').split(',') for line in det_]
    except FileNotFoundError:
        assert False, ("Make sure to download a WandB results csv file, to put it in the 'graphics' folder, and to call"
                       " the correct name.")
    det_.close()
    initial_df = pd.DataFrame(det[1:], columns=det[0])
    initial_df.replace('', 1, inplace=True)

    # We transform the numerical entities to floats from strings
    for numerical in numerical_results + metrics:
        try:
            initial_df = initial_df.astype({numerical: float})
        except ValueError:
            pass

    # We create the dictionnary containing the relevant aggregated results
    final_results = {}

    for i in range(len(metrics)):
        # We only keep the relevant column values
        df = initial_df[hyperparameters + [metrics[i]] + numerical_results]

        # We create the average and std of the numerical entities, so we group by the other values
        df_mea = df.groupby(hyperparameters).mean().reset_index()
        df_std = df.groupby(hyperparameters).std().reset_index()

        # We merge together the averaged results and the std-ed results
        df_mea_std = df_mea.merge(df_std, left_on=hyperparameters,
                                          right_on=hyperparameters)

        # We now take the best set of hyperparameters...
        df_best = df_mea[last_distinctions + [metrics[i]]].groupby(last_distinctions).min().reset_index()

        # ... and retrieve their corresponding averaged and std-ed error and other results.
        # The averaged results take the same name as the averaged ones, but with "_x" appended (std-ed: "_y").
        numerical_results_x, numerical_results_y = [], []
        for num in [metrics[i]] + numerical_results:
            numerical_results_x.append(num + '_x')
            numerical_results_y.append(num + '_y')

        df_best_with_info = df_best.merge(df_mea_std, left_on=last_distinctions+[metrics[i]],
                                                      right_on=last_distinctions+[metrics[i] + '_x'],
                                                      how='left')

        # We remove the doubloons
        df_best_with_info = df_best_with_info.groupby(last_distinctions).min().reset_index()

        # We make sure to only keep the relevant features
        if type == 'distributions_all':
            df_best_with_info = df_best_with_info[last_distinctions + numerical_results_x + numerical_results_y + ['distribution']]
        else:
            df_best_with_info = df_best_with_info[last_distinctions + numerical_results_x + numerical_results_y]

        # We make sure the lines are properly sorted
        df_best_with_info.sort_values(by=last_distinctions + numerical_results_x + numerical_results_y)

        # We (optionaly) display the different columns of the resulting pandas dataframe.
        if show:
            for j in range(len(df_best_with_info.columns)):
                print(j, df_best_with_info.columns[j])
            print()

        # We update the relevant results dictinnary
        final_results[f"{i}"] = np.array(df_best_with_info)

    # Finally, we generate the latex table
    for pred_name in np.unique(final_results['0'][:, 0]):
        n_datasets = len(np.unique(final_results['0'][final_results['0'][:, 0] == pred_name, 1]))
        if type == 'regular':
            generate_latex_table(final_results, pred_name)
        elif type == 'distributions_all':
            generate_latex_table_distr_all(final_results, pred_name)
        elif type == 'heuristics':
            generate_latex_table_heuristics(final_results, np.unique(final_results['0'][:, 0]))
            break
        elif type == 'error_min':
            generate_error_latex_table(final_results, pred_name, n_datasets)
        elif type == 'distributions':
            generate_distr_latex_table(final_results, pred_name, n_datasets)
        else:
            assert False

def generate_latex_table(final_results, pred_name):
    last_dataset = ''
    Ben, FO, SO, Bin, CBound, Test = '', '', '', '', '', ''
    Ben_err, FO_err, SO_err, Bin_err, CBound_err, Test_err = '', '', '', '', '', ''
    Ben_std, FO_std, SO_std, Bin_std, CBound_std, Test_std = '', '', '', '', '', ''
    Ben_err_std, FO_err_std, SO_err_std, Bin_err_std, CBound_err_std, Test_err_std = '', '', '', '', '', ''
    for i in range(len(final_results["0"])):
        if final_results["0"][i][0] == pred_name:
            if final_results["0"][i][1] != last_dataset and last_dataset != '':
                print(f"{last_dataset} & {FO} $\pm$ {FO_std} & {FO_err} $\pm$ {FO_err_std} & {SO} $\pm$ {SO_std} & {SO_err} $\pm$ {SO_err_std} & {Bin} $\pm$ {Bin_std} & {Bin_err} $\pm$ {Bin_err_std} & {CBound} $\pm$ {CBound_std} & {CBound_err} $\pm$ {CBound_err_std} & {Test} $\pm$ {Test_std} & {Test_err} $\pm$ {Test_err_std} & {Ben} $\pm$ {Ben_std} & {Ben_err} $\pm$ {Ben_err_std} \\\ ")
                Ben, FO, SO, Bin, CBound, Test = '', '', '', '', '', ''
                Ben_err, FO_err, SO_err, Bin_err, CBound_err, Test_err = '', '', '', '', '', ''
                Ben_std, FO_std, SO_std, Bin_std, CBound_std, Test_std = '', '', '', '', '', ''
                Ben_err_std, FO_err_std, SO_err_std, Bin_err_std, CBound_err_std, Test_err_std = '', '', '', '', '', ''
            last_dataset = final_results["0"][i][1]
            if final_results["0"][i][2] == 'FO':
                FO = np.round(final_results["1"][i][3] * 100, 1)
                FO_err = np.round(final_results["1"][i][4] * 100, 1)
                FO_std = np.round(final_results["1"][i][6] * 100, 1)
                FO_err_std = np.round(final_results["1"][i][7] * 100, 1)
                Ben = np.round(final_results["0"][i][3] * 100, 1)
                Ben_err = np.round(final_results["0"][i][4] * 100, 1)
                Ben_std = np.round(final_results["0"][i][6] * 100, 1)
                Ben_err_std = np.round(final_results["0"][i][7] * 100, 1)
            elif final_results["0"][i][2] == 'SO':
                SO = np.round(final_results["1"][i][3] * 100, 1)
                SO_err = np.round(final_results["1"][i][4] * 100, 1)
                SO_std = np.round(final_results["1"][i][6] * 100, 1)
                SO_err_std = np.round(final_results["1"][i][7] * 100, 1)
            elif final_results["1"][i][2] == 'Bin':
                Bin = np.round(final_results["1"][i][3] * 100, 1)
                Bin_err = np.round(final_results["1"][i][4] * 100, 1)
                Bin_std = np.round(final_results["1"][i][6] * 100, 1)
                Bin_err_std = np.round(final_results["1"][i][7] * 100, 1)
            elif final_results["1"][i][2] == 'Cbound':
                CBound = np.round(final_results["1"][i][3] * 100, 1)
                CBound_err = np.round(final_results["1"][i][5] * 100, 1)
                CBound_std = np.round(final_results["1"][i][6] * 100, 1)
                CBound_err_std = np.round(final_results["1"][i][8] * 100, 1)
            elif final_results["0"][i][2] == 'VCdim':
                Test = np.round(final_results["1"][i][3] * 100, 1)
                Test_err = np.round(final_results["1"][i][4] * 100, 1)
                Test_std = np.round(final_results["1"][i][6] * 100, 1)
                Test_err_std = np.round(final_results["1"][i][7] * 100, 1)
    print(f"{last_dataset} & {FO} $\pm$ {FO_std} & {FO_err} $\pm$ {FO_err_std} & {SO} $\pm$ {SO_std} & {SO_err} $\pm$ {SO_err_std} & {Bin} $\pm$ {Bin_std} & {Bin_err} $\pm$ {Bin_err_std} & {CBound} $\pm$ {CBound_std} & {CBound_err} $\pm$ {CBound_err_std} & {Test} $\pm$ {Test_std} & {Test_err} $\pm$ {Test_err_std} & {Ben} $\pm$ {Ben_std} & {Ben_err} $\pm$ {Ben_err_std} \\\ ")
    print("\hline")

def generate_latex_table_distr_all(final_results, pred_name):
    last_dataset = ''
    Ben, FO, SO, Bin, CBound, Test = '', '', '', '', '', ''
    for i in range(len(final_results["0"])):
        if final_results["0"][i][0] == pred_name:
            if final_results["0"][i][1] != last_dataset and last_dataset != '':
                print(f"{last_dataset} & {FO} & {SO} & {Bin} & {CBound} & {Test} & {Ben} \\\ ")
                Ben, FO, SO, Bin, CBound, Test = '', '', '', '', '', ''
            last_dataset = final_results["0"][i][1]
            if final_results["0"][i][2] == 'FO':
                FO = final_results["1"][i][5]
                Ben = final_results["1"][i][5]
            elif final_results["0"][i][2] == 'SO':
                SO = final_results["1"][i][5]
            elif final_results["1"][i][2] == 'Bin':
                Bin = final_results["1"][i][5]
            elif final_results["1"][i][2] == 'Cbound':
                CBound = final_results["1"][i][5]
            elif final_results["0"][i][2] == 'VCdim':
                Test = final_results["1"][i][5]
    print(f"{last_dataset} & {FO} & {SO} & {Bin} & {CBound} & {Test} & {Ben} \\\ ")
    print("\hline")

def generate_latex_table_heuristics(final_results, pred_names):
    last_dataset = ''
    categorical_0_b, dirichlet_0_b, gaussian_0_b = [], [], []
    categorical_1_b, dirichlet_1_b, gaussian_1_b = [], [], []
    categorical_2_b, dirichlet_2_b, gaussian_2_b = [], [], []
    categorical_3_b, dirichlet_3_b, gaussian_3_b = [], [], []
    categorical_0_e, dirichlet_0_e, gaussian_0_e = [], [], []
    categorical_1_e, dirichlet_1_e, gaussian_1_e = [], [], []
    categorical_2_e, dirichlet_2_e, gaussian_2_e = [], [], []
    categorical_3_e, dirichlet_3_e, gaussian_3_e = [], [], []
    for pred_name in [pred_names[1], pred_names[0]]:
        for i in range(len(final_results["0"])):
            if final_results["0"][i][0] == pred_name:
                if final_results["0"][i][1] != last_dataset and last_dataset != '':
                    pass
                last_dataset = final_results["0"][i][1]
                if final_results["0"][i][2] == 'categorical':
                    categorical_0_b.append(np.round(final_results["0"][i][4] * 100, 1))
                    categorical_1_b.append(np.round(final_results["0"][i][5] * 100, 1))
                    categorical_2_b.append(np.round(final_results["0"][i][6] * 100, 1))
                    categorical_3_b.append(np.round(final_results["0"][i][3] * 100, 1))
                    categorical_0_e.append(np.round(final_results["0"][i][7] * 100, 1))
                    categorical_1_e.append(np.round(final_results["0"][i][8] * 100, 1))
                    categorical_2_e.append(np.round(final_results["0"][i][9] * 100, 1))
                    categorical_3_e.append(np.round(final_results["0"][i][10] * 100, 1))
                elif final_results["0"][i][2] == 'dirichlet':
                    dirichlet_0_b.append(np.round(final_results["0"][i][4] * 100, 1))
                    dirichlet_1_b.append(np.round(final_results["0"][i][5] * 100, 1))
                    dirichlet_2_b.append(np.round(final_results["0"][i][6] * 100, 1))
                    dirichlet_3_b.append(np.round(final_results["0"][i][3] * 100, 1))
                    dirichlet_0_e.append(np.round(final_results["0"][i][7] * 100, 1))
                    dirichlet_1_e.append(np.round(final_results["0"][i][8] * 100, 1))
                    dirichlet_2_e.append(np.round(final_results["0"][i][9] * 100, 1))
                    dirichlet_3_e.append(np.round(final_results["0"][i][10] * 100, 1))
                elif final_results["0"][i][2] == 'gaussian':
                    gaussian_0_b.append(np.round(final_results["0"][i][4] * 100, 1))
                    gaussian_1_b.append(np.round(final_results["0"][i][5] * 100, 1))
                    gaussian_2_b.append(np.round(final_results["0"][i][6] * 100, 1))
                    gaussian_3_b.append(np.round(final_results["0"][i][3] * 100, 1))
                    gaussian_0_e.append(np.round(final_results["0"][i][7] * 100, 1))
                    gaussian_1_e.append(np.round(final_results["0"][i][8] * 100, 1))
                    gaussian_2_e.append(np.round(final_results["0"][i][9] * 100, 1))
                    gaussian_3_e.append(np.round(final_results["0"][i][10] * 100, 1))
    ####
    n = len(categorical_0_b)  # number of elements (same for all vectors)
    x = np.arange(n)  # x locations for the groups

    fig, ax = plt.subplots(figsize=(10, 6))

    bar_width = 0.6  # width of the bars; same width -> true overlap

    ax.bar(x, categorical_0_b, width=bar_width, alpha=0.75, label='Without any heuristic', color='tab:green')
    ax.bar(x, categorical_1_b, width=bar_width, alpha=0.75, label='With heuristic 1', color='tab:red')
    ax.bar(x, categorical_2_b, width=bar_width, alpha=0.75, label='With heuristics 1+2', color='tab:orange')
    ax.bar(x, categorical_3_b, width=bar_width, alpha=0.75, label='With heuristics 1+2+3', color='tab:blue')
    print(categorical_0_e)
    for k in range(n):
        ax.text(x[k] - 0.25, categorical_0_b[k] + 0.50, '+' + str(np.round(categorical_1_e[k] - categorical_0_e[k],4)), c='tab:blue')
        ax.text(x[k] - 0.25, categorical_0_b[k] + 2.75, '+' + str(np.round(categorical_2_e[k] - categorical_1_e[k],4)), c='tab:orange')
        ax.text(x[k] - 0.25, categorical_0_b[k] + 5.00, '+' + str(np.round(categorical_3_e[k] - categorical_2_e[k],4)), c='tab:red')

    ax.set_xlabel('Dataset name', fontsize=16)
    ax.set_ylabel('Bound and test error value (%)', fontsize=16)
    ax.set_xticks(x, ['ADULT', 'CODRNA', 'HABER', 'MUSH', 'PHIS', 'SVMG', 'TT', 'FASHION', 'MNIST', 'PEND', 'PROTEIN', 'SENSOR'],
                  rotation=30, fontsize=12)
    text_row_handle_1 = plt.plot([-10], marker="$+0.0$", markersize=16, linestyle="", c='tab:blue')[0]
    text_row_handle_2 = plt.plot([-10], marker="$+0.0$", markersize=16, linestyle="", c='tab:orange')[0]
    text_row_handle_3 = plt.plot([-10], marker="$+0.0$", markersize=16, linestyle="", c='tab:red')[0]

    # 4. Insert your custom text and handle at your desired position (e.g., index 0 for the top row)
    handles, labels = plt.gca().get_legend_handles_labels()
    handles.insert(0, text_row_handle_1)
    handles.insert(0, text_row_handle_2)
    handles.insert(0, text_row_handle_3)
    labels.insert(0, "Variation in test error after heuristic 3")
    labels.insert(0, "Variation in test error after heuristic 2")
    labels.insert(0, "Variation in test error after heuristic 1")

    # 5. Render the final legend
    ax.legend(handles, labels, fontsize=8, loc='upper left')
    ax.set_ylim(0,80)

    plt.tight_layout()
    plt.savefig('categorical.png', dpi=150)
    plt.show()
    ####
    n = len(dirichlet_0_b)  # number of elements (same for all vectors)
    x = np.arange(n)  # x locations for the groups

    fig, ax = plt.subplots(figsize=(10, 6))

    bar_width = 0.6  # width of the bars; same width -> true overlap

    ax.bar(x, dirichlet_0_b, width=bar_width, alpha=0.75, label='Without any heuristic', color='tab:green')
    ax.bar(x, dirichlet_1_b, width=bar_width, alpha=0.75, label='With heuristic 1', color='tab:red')
    ax.bar(x, dirichlet_2_b, width=bar_width, alpha=0.75, label='With heuristics 1+2', color='tab:orange')
    ax.bar(x, dirichlet_3_b, width=bar_width, alpha=0.75, label='With heuristics 1+2+3', color='tab:blue')
    for k in range(n):
        ax.text(x[k] - 0.25, dirichlet_0_b[k] + 1.00, '+' + str(np.round(dirichlet_1_e[k] - dirichlet_0_e[k],4)), c='tab:blue')
        ax.text(x[k] - 0.25, dirichlet_0_b[k] + 5.00, '+' + str(np.round(dirichlet_2_e[k] - dirichlet_1_e[k],4)), c='tab:orange')
        ax.text(x[k] - 0.25, dirichlet_0_b[k] + 9.00, '+' + str(np.round(dirichlet_3_e[k] - dirichlet_2_e[k],4)), c='tab:red')

    ax.set_xlabel('Dataset name', fontsize=16)
    ax.set_ylabel('Bound and test error value (%)', fontsize=16)
    ax.set_xticks(x, ['ADULT', 'CODRNA', 'HABER', 'MUSH', 'PHIS', 'SVMG', 'TT', 'FASHION', 'MNIST', 'PEND', 'PROTEIN',
                      'SENSOR'],
                  rotation=30, fontsize=12)
    text_row_handle_1 = plt.plot([-10], marker="$+0.0$", markersize=16, linestyle="", c='tab:blue')[0]
    text_row_handle_2 = plt.plot([-10], marker="$+0.0$", markersize=16, linestyle="", c='tab:orange')[0]
    text_row_handle_3 = plt.plot([-10], marker="$+0.0$", markersize=16, linestyle="", c='tab:red')[0]

    # 4. Insert your custom text and handle at your desired position (e.g., index 0 for the top row)
    handles, labels = plt.gca().get_legend_handles_labels()
    handles.insert(0, text_row_handle_1)
    handles.insert(0, text_row_handle_2)
    handles.insert(0, text_row_handle_3)
    labels.insert(0, "Variation in test error after heuristic 3")
    labels.insert(0, "Variation in test error after heuristic 2")
    labels.insert(0, "Variation in test error after heuristic 1")

    # 5. Render the final legend
    ax.legend(handles, labels, fontsize=8)
    ax.set_ylim(0,135)

    plt.tight_layout()
    plt.savefig('dirichlet.png', dpi=150)
    plt.show()
    ####
    n = len(gaussian_0_b[:7])  # number of elements (same for all vectors)
    x = np.arange(n)  # x locations for the groups

    fig, ax = plt.subplots(figsize=(10, 6))

    bar_width = 0.6  # width of the bars; same width -> true overlap

    ax.bar(x, gaussian_0_b[:7], width=bar_width, alpha=0.75, label='Bound value without any heuristic', color='tab:green')
    ax.bar(x, gaussian_1_b[:7], width=bar_width, alpha=0.75, label='Bound value with heuristic 1', color='tab:red')
    ax.bar(x, gaussian_2_b[:7], width=bar_width, alpha=0.75, label='Bound value with heuristics 1+2', color='tab:orange')
    ax.bar(x, gaussian_3_b[:7], width=bar_width, alpha=0.75, label='Bound value with heuristics 1+2+3', color='tab:blue')
    for k in range(n):
        ax.text(x[k] - 0.15, gaussian_0_b[k] + 1.00, '+' + str(np.round(gaussian_1_e[k] - gaussian_0_e[k],4)), c='tab:blue')
        ax.text(x[k] - 0.15, gaussian_0_b[k] + 4.75, '+' + str(np.round(gaussian_2_e[k] - gaussian_1_e[k],4)), c='tab:orange')
        ax.text(x[k] - 0.15, gaussian_0_b[k] + 8.50, '+' + str(np.round(gaussian_3_e[k] - gaussian_2_e[k],4)), c='tab:red')

    ax.set_xlabel('Dataset name', fontsize=16)
    ax.set_ylabel('Bound and test error value (%)', fontsize=16)
    ax.set_xticks(x, ['ADULT', 'CODRNA', 'HABER', 'MUSH', 'PHIS', 'SVMG', 'TT'],
                  rotation=30, fontsize=12)
    text_row_handle_1 = plt.plot([-10], marker="$+0.0$", markersize=16, linestyle="", c='tab:blue')[0]
    text_row_handle_2 = plt.plot([-10], marker="$+0.0$", markersize=16, linestyle="", c='tab:orange')[0]
    text_row_handle_3 = plt.plot([-10], marker="$+0.0$", markersize=16, linestyle="", c='tab:red')[0]

    # 4. Insert your custom text and handle at your desired position (e.g., index 0 for the top row)
    handles, labels = plt.gca().get_legend_handles_labels()
    handles.insert(0, text_row_handle_1)
    handles.insert(0, text_row_handle_2)
    handles.insert(0, text_row_handle_3)
    labels.insert(0, "Variation in test error after heuristic 3")
    labels.insert(0, "Variation in test error after heuristic 2")
    labels.insert(0, "Variation in test error after heuristic 1")

    # 5. Render the final legend
    ax.legend(handles, labels, fontsize=8)

    plt.tight_layout()
    ax.set_ylim(0, 115)
    plt.savefig('gaussian.png', dpi=150)
    plt.show()

def generate_error_latex_table(final_results, pred_name, n_datasets):
    first = "\multirow{"+str(n_datasets)+"}{*}{"+pred_name+"}"
    last_dataset = ''
    Ben, FO, SO, Bin, CBound, Test = '', '', '', '', '', ''
    Ben_err, FO_err, SO_err, Bin_err, CBound_err, Test_err = '', '', '', '', '', ''
    Ben_std, FO_std, SO_std, Bin_std, CBound_std, Test_std = '', '', '', '', '', ''
    Ben_err_std, FO_err_std, SO_err_std, Bin_err_std, CBound_err_std, Test_err_std = '', '', '', '', '', ''
    for i in range(len(final_results["0"])):
        if final_results["0"][i][0] == pred_name:
            if final_results["0"][i][1] != last_dataset and last_dataset != '':
                #print(f"{first} & {last_dataset} & {FO} $\pm$ {FO_std} & {FO_err} $\pm$ {FO_err_std} & {SO} $\pm$ {SO_std} & {SO_err} $\pm$ {SO_err_std} & {Bin} $\pm$ {Bin_std} & {Bin_err} $\pm$ {Bin_err_std} & {CBound} $\pm$ {CBound_std} & {CBound_err} $\pm$ {CBound_err_std} & {Ben} $\pm$ {Ben_std} & {Ben_err} $\pm$ {Ben_err_std} & {Test} $\pm$ {Test_std} & {Test_err} $\pm$ {Test_err_std} \\\ ")
                print(f"{last_dataset} & {FO} $\pm$ {FO_std} & {FO_err} $\pm$ {FO_err_std} & {SO} $\pm$ {SO_std} & {SO_err} $\pm$ {SO_err_std} & {Bin} $\pm$ {Bin_std} & {Bin_err} $\pm$ {Bin_err_std} & {CBound} $\pm$ {CBound_std} & {CBound_err} $\pm$ {CBound_err_std} & {Test} $\pm$ {Test_std} & {Test_err} $\pm$ {Test_err_std} & {Ben} $\pm$ {Ben_std} & {Ben_err} $\pm$ {Ben_err_std} \\\ ")
                first = ''
                Ben, FO, SO, Bin, CBound, Test = '', '', '', '', '', ''
                Ben_err, FO_err, SO_err, Bin_err, CBound_err, Test_err = '', '', '', '', '', ''
                Ben_std, FO_std, SO_std, Bin_std, CBound_std, Test_std = '', '', '', '', '', ''
                Ben_err_std, FO_err_std, SO_err_std, Bin_err_std, CBound_err_std, Test_err_std = '', '', '', '', '', ''
            last_dataset = final_results["0"][i][1]
            if final_results["0"][i][2] == 'FO':
                FO = np.round(final_results["1"][i][3] * 100, 1)
                FO_err = np.round(final_results["1"][i][4] * 100, 1)
                FO_std = np.round(final_results["1"][i][6] * 100, 1)
                FO_err_std = np.round(final_results["1"][i][7] * 100, 1)
                Ben = np.round(final_results["0"][i][5] * 100, 1)
                Ben_err = np.round(final_results["0"][i][4] * 100, 1)
                Ben_std = np.round(final_results["0"][i][8] * 100, 1)
                Ben_err_std = np.round(final_results["0"][i][7] * 100, 1)
            elif final_results["0"][i][2] == 'SO':
                SO = np.round(final_results["1"][i][3] * 100, 1)
                SO_err = np.round(final_results["1"][i][4] * 100, 1)
                SO_std = np.round(final_results["1"][i][6] * 100, 1)
                SO_err_std = np.round(final_results["1"][i][7] * 100, 1)
            elif final_results["1"][i][2] == 'Bin':
                Bin = np.round(final_results["1"][i][3] * 100, 1)
                Bin_err = np.round(final_results["1"][i][4] * 100, 1)
                Bin_std = np.round(final_results["1"][i][6] * 100, 1)
                Bin_err_std = np.round(final_results["1"][i][7] * 100, 1)
            elif final_results["1"][i][2] == 'Cbound':
                CBound = np.round(final_results["1"][i][3] * 100, 1)
                CBound_err = np.round(final_results["1"][i][4] * 100, 1)
                CBound_std = np.round(final_results["1"][i][6] * 100, 1)
                CBound_err_std = np.round(final_results["1"][i][7] * 100, 1)
            elif final_results["0"][i][2] == 'Test':
                Test = np.round(final_results["1"][i][3] * 100, 1)
                Test_err = np.round(final_results["1"][i][4] * 100, 1)
                Test_std = np.round(final_results["1"][i][6] * 100, 1)
                Test_err_std = np.round(final_results["1"][i][7] * 100, 1)
    # print(f"{first} & {last_dataset} & {FO} $\pm$ {FO_std} & {FO_err} $\pm$ {FO_err_std} & {SO} $\pm$ {SO_std} & {SO_err} $\pm$ {SO_err_std} & {Bin} $\pm$ {Bin_std} & {Bin_err} $\pm$ {Bin_err_std} & {CBound} $\pm$ {CBound_std} & {CBound_err} $\pm$ {CBound_err_std} & {Ben} $\pm$ {Ben_std} & {Ben_err} $\pm$ {Ben_err_std} & {Test} $\pm$ {Test_std} & {Test_err} $\pm$ {Test_err_std} \\\ ")
    print(f"{last_dataset} & {FO} $\pm$ {FO_std} & {FO_err} $\pm$ {FO_err_std} & {SO} $\pm$ {SO_std} & {SO_err} $\pm$ {SO_err_std} & {Bin} $\pm$ {Bin_std} & {Bin_err} $\pm$ {Bin_err_std} & {CBound} $\pm$ {CBound_std} & {CBound_err} $\pm$ {CBound_err_std} & {Test} $\pm$ {Test_std} & {Test_err} $\pm$ {Test_err_std} & {Ben} $\pm$ {Ben_std} & {Ben_err} $\pm$ {Ben_err_std}\\\ ")
    print("\hline")

def generate_distr_latex_table(final_results, pred_name, n_datasets):
    first = "\multirow{"+str(n_datasets)+"}{*}{"+pred_name+"}"
    last_dataset = ''
    categorical, dirichlet, gaussian = '', '', ''
    categorical_err, dirichlet_err, gaussian_err = '', '', ''
    categorical_std, dirichlet_std, gaussian_std = '', '', ''
    categorical_err_std, dirichlet_err_std, gaussian_err_std = '', '', ''
    for i in range(len(final_results["0"])):
        if final_results["0"][i][0] == pred_name:
            if final_results["0"][i][1] != last_dataset and last_dataset != '':
                print(f"{first} & {last_dataset} & {categorical} $\pm$ {categorical_std} & {categorical_err} $\pm$ {categorical_err_std} & {dirichlet} $\pm$ {dirichlet_std} & {dirichlet_err} $\pm$ {dirichlet_err_std} & {gaussian} $\pm$ {gaussian_std} & {gaussian_err} $\pm$ {gaussian_err_std} \\\ ")
                first = ''
                categorical, dirichlet, gaussian = '', '', ''
                categorical_err, dirichlet_err, gaussian_err = '', '', ''
                categorical_std, dirichlet_std, gaussian_std = '', '', ''
                categorical_err_std, dirichlet_err_std, gaussian_err_std = '', '', ''
            last_dataset = final_results["0"][i][1]
            if final_results["0"][i][2] == 'categorical':
                categorical = np.round(final_results["0"][i][3] * 100, 1)
                categorical_err = np.round(final_results["0"][i][4] * 100, 1)
                categorical_std = np.round(final_results["0"][i][6] * 100, 1)
                categorical_err_std = np.round(final_results["0"][i][7] * 100, 1)
            elif final_results["0"][i][2] == 'dirichlet':
                dirichlet = np.round(final_results["0"][i][3] * 100, 1)
                dirichlet_err = np.round(final_results["0"][i][4] * 100, 1)
                dirichlet_std = np.round(final_results["0"][i][6] * 100, 1)
                dirichlet_err_std = np.round(final_results["0"][i][7] * 100, 1)
            elif final_results["0"][i][2] == 'gaussian':
                gaussian = np.round(final_results["0"][i][3] * 100, 1)
                gaussian_err = np.round(final_results["0"][i][4] * 100, 1)
                gaussian_std = np.round(final_results["0"][i][6] * 100, 1)
                gaussian_err_std = np.round(final_results["0"][i][7] * 100, 1)
    print(f"{first} & {last_dataset} & {categorical} $\pm$ {categorical_std} & {categorical_err} $\pm$ {categorical_err_std} & {dirichlet} $\pm$ {dirichlet_std} & {dirichlet_err} $\pm$ {dirichlet_err_std} & {gaussian} $\pm$ {gaussian_std} & {gaussian_err} $\pm$ {gaussian_err_std} \\\ ")
    print("\hline")

file = 'data.csv'
hyperparams = ['n', 'batch_size', 'dataset', 'delta', 'distribution', 'is_using_wandb', 'lr', 'num_epochs',
               'num_trials', 'num_workers', 'order', 'pred', 'prior', 'project_name', 'rand_N', 'risk', 'stump_init']
csv_to_latex(file_name=file,
             hyperparameters=hyperparams,
             type='heuristics',  # type \in ['regular', 'error_min', 'distributions', 'distributions_all', 'heuristics']
             show=True)