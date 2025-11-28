python run_llm_hf_test.py \
    --task ATSC \
    --dataset rest \
    --dataname test.csv \
    --device cuda:0 \
    --batch_size 8 \
    --seed 42 \
    --max_len 700 \
    --section d_c \
    #--generate_reasons \
    #--model /T20200133/Model/Qwen/Qwen2.5-3B-Instruct \
    #--generate_reasons \
    # --generate_views \
    # --prompt v_d_feedback_reason_uncertain_rest \
    # --w_o f \


