export WANDB_MODE=offline

torchrun --standalone --nnodes 1 --nproc-per-node 4 vla-scripts/finetune_new_model.py \
  --vla_path /data/Users/lyx/.cache/huggingface/hub/models--moojink--openvla-7b-oft-finetuned-libero-spatial/snapshots/6d0231af0e48c5985f1ff86908f4674b84bc049b \
  --data_root_dir /data/Users/lyx/code/openvla_oft_vggt_model/openvla-oft/datasets/modified_libero_rlds/ \
  --dataset_name libero_spatial_no_noops \
  --run_root_dir /data/Users/lyx/code/openvla_oft_vggt_model/openvla-oft/check_point_for_new_model/ \
  --use_l1_regression True \
  --use_diffusion False \
  --use_film False \
  --use_vggt True \
  --freeze_vggt True \
  --num_images_in_input 2 \
  --use_proprio True \
  --batch_size 1 \
  --learning_rate 5e-4 \
  --num_steps_before_decay 100000 \
  --max_steps 150005 \
  --save_freq 10000 \
  --save_latest_checkpoint_only False \
  --image_aug True \
  --lora_rank 16 \
  --wandb_entity "YOUR_WANDB_ENTITY" \
  --wandb_project "YOUR_WANDB_PROJECT" \
  --run_id_note parallel_dec--8_acts_chunk--continuous_acts--L1_regression--3rd_person_img--wrist_img--proprio_state \

# batch size原本是8的，lora rank原本是32
# save_freq原本应该是10000，1是测试