# python run_llm_hf_test.py \
#     --task ATSC \
#     --dataset laptop \
#     --myTest test_new.csv \
#     --device cuda:0 \
#     --batch_size 32 \
#     --seed 1 \
#     --max_len 650 \
#     --mode judge \
#     --prompt v_d_feedback_reason_uncertain_rest \
#     --d_c \
#     # --generate_reasons \
#     # --generate_views \
#     #--model /T20200133/sun/Model/google/flan-t5-xl
#     # --model /home/Model/llama2-13b \

python run_llm_hf_test.py \
    --task ATSC \
    --dataset laptop \
    --myTest test_new.csv \
    --device cuda:0 \
    --batch_size 32 \
    --seed 1 \
    --max_len 650 \
    --mode judge \
    --prompt laptop_4shot \
    --d_c \
    # --generate_views \
    # --generate_reasons \
    #--model /T20200133/sun/Model/google/flan-t5-xl
    #--model /home/Model/llama2-13b \
