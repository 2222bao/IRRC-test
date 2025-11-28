python run_llm_hf_test.py \
    --task ATSC \
    --dataset laptop \
    --dataname test.csv \
    --device cuda:0 \
    --batch_size 8 \
    --seed 28 \
    --max_len 700 \
    --section d_c \
    #--model /T20200133/Model/Qwen/Qwen2.5-14B-Instruct
    # --generate_views \
    # --generate_reasons \
    # --prompt v_d_feedback_reason_uncertain_rest \
    # --w_o f \
