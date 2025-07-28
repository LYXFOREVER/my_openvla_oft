"""
尝试使用加入了vggt的模型。读取方式会不一样
"""

import pickle
from experiments.robot.libero.run_libero_eval import GenerateConfig
from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, get_vla_v2, get_vla_action
from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM

# Instantiate config (see class GenerateConfig in experiments/robot/libero/run_libero_eval.py for definitions)
cfg = GenerateConfig(
    pretrained_checkpoint = "moojink/openvla-7b-oft-finetuned-libero-spatial",
    use_l1_regression = True,
    use_diffusion = False,
    use_film = False,
    num_images_in_input = 2,
    use_proprio = True,
    load_in_8bit = False,
    load_in_4bit = False,
    center_crop = True,
    num_open_loop_steps = NUM_ACTIONS_CHUNK,
    unnorm_key = "libero_spatial_no_noops",
)

# Load OpenVLA-OFT policy and inputs processor
vla = get_vla_v2(cfg)
vla.to("cuda")
processor = get_processor(cfg)

# Load MLP action head to generate continuous actions (via L1 regression)
action_head = get_action_head(cfg, llm_dim=vla.llm_dim)

# Load proprio projector to map proprio to language embedding space
proprio_projector = get_proprio_projector(cfg, llm_dim=vla.llm_dim, proprio_dim=PROPRIO_DIM)

# Load sample observation:
#   observation (dict): {
#     "full_image": primary third-person image,
#     "wrist_image": wrist-mounted camera image,
#     "state": robot proprioceptive state,
#     "task_description": task description,
#   }
with open("experiments/robot/libero/sample_libero_spatial_observation.pkl", "rb") as file:
    observation = pickle.load(file)
# observation的结构是一个字典，包括full_image,wrist_imgage,两个都是array(……)dtype=uint8.以及state(一个有8个实数的array列表，应该是机器状态)以及task_description(文本描述)
#print(observation)

# Generate robot action chunk (sequence of future actions)
actions = get_vla_action(cfg, vla, processor, observation, observation["task_description"], action_head, proprio_projector)
print("Generated action chunk:")
for act in actions:
    print(act)


# 尝试保存这个奇怪的模型
import os
import torch
openvla_oft_vggt_path = "/data7/Users/lyx/.cache/huggingface/hub/models--openvla-oft-vggt"
openvla_oft_path = os.path.join(openvla_oft_vggt_path, "openvla_oft")
openvla_oft_action_head_path = os.path.join(openvla_oft_path, "action_head.pt")
openvla_oft_proprio_projector_path = os.path.join(openvla_oft_path, "proprio_projector.pt")
vggt_path = os.path.join(openvla_oft_vggt_path,"vggt")
# 保存openvla_oft的骨干
vla.save_pretrained(openvla_oft_path)
processor.save_pretrained(openvla_oft_path)
# 保存openvla_oft的action head, proprio_projector
torch.save(action_head.state_dict(), openvla_oft_action_head_path)
torch.save(proprio_projector.state_dict(), openvla_oft_proprio_projector_path)
# 单独保存vggt
vla.vision_backbone.vggt_featurizer.save_pretrained(vggt_path)


# 下面这两种都没有保存在safetensors里面，都是保存在pt文件了。具体保存在哪里了也不知道，好像是在远程下载的
#action_head.save_pretrained("/data7/Users/lyx/.cache/huggingface/hub/models--openvla-oft-vggt")
#proprio_projector.save_pretrained("/data7/Users/lyx/.cache/huggingface/hub/models--openvla-oft-vggt")