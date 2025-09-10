# Launch LIBERO-Spatial evals
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint /data/Users/lyx/code/openvla_oft_vggt_model/openvla-oft/check_point_for_new_model/6d0231af0e48c5985f1ff86908f4674b84bc049b+libero_spatial_no_noops+b1+lr-0.0005+lora-r16+dropout-0.0--image_aug--parallel_dec--8_acts_chunk--continuous_acts--L1_regression--3rd_person_img--wrist_img--proprio_state--20000_chkpt \
  --task_suite_name libero_spatial \
  --lora_rank 16 \
  --use_vggt True \
  --resume True

# --task_suite_name 可以在 libero_spatial, libero_object, libero_goal, libero_10当中选取