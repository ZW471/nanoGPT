export OMP_NUM_THREADS=8
screen -L -Logfile ./logs/recurrent_gpt_2.log torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py