from MMSA import MMSA_run
if __name__ == "__main__":
    #MMSA_run('lmf', 'mosi', seeds=[1111, 1112, 1113], gpu_ids=[0])
    #MMSA_run('misa', 'mosei', seeds=[1111, 1112, 1113], gpu_ids=[0],num_workers=0)
    MMSA_run('misa', 'mosei', seeds=[1111, 1112, 1113], gpu_ids=[0], num_workers=0,model_save_dir="E:/bishe_pro/results",
    res_save_dir="E:/bishe_pro/results",log_dir= "E:/bishe_pro/results")
