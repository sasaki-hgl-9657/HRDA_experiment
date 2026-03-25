# Obtained from: https://github.com/lhoyer/DAFormer
# Modifications: Add HR, LR, and attention visualization
# ---------------------------------------------------------------
# Copyright (c) 2021-2022 ETH Zurich, Lukas Hoyer. All rights reserved.
# Licensed under the Apache License, Version 2.0
# ---------------------------------------------------------------

#!/bin/bash

# pseudo label 作成時は, /root/data/hrda/work_dirs/synHR2csHR_hrda_26acf/synHR2csHR_hrda_26acf.json
# のl.516を適切に編集しpredにRGBで作成
# その後, convert_preds_to_pseudo_labels.pyを実行(predから直接作成するため, mvはしない)

TEST_ROOT=$1
CONFIG_FILE="${TEST_ROOT}/gtaHR2csHR_hrda_246ef.json"
# CONFIG_FILE="${TEST_ROOT}/synHR2csHR_hrda_26acf.json"
# CHECKPOINT_FILE="${TEST_ROOT}/iter_28000_relevant.pth"
# CONFIG_FILE="${TEST_ROOT}/*gta*.json"
# CHECKPOINT_FILE="${TEST_ROOT}/best*.pth"

CHECKPOINT_FILE="${TEST_ROOT}/iter_40000*.pth"
SHOW_DIR="${TEST_ROOT}/preds"
echo 'Config File:' $CONFIG_FILE
echo 'Checkpoint File:' $CHECKPOINT_FILE
echo 'Predictions Output Directory:' $SHOW_DIR
python -m tools.test ${CONFIG_FILE} ${CHECKPOINT_FILE} --eval mIoU --show-dir ${SHOW_DIR} --opacity 1 --eval-options "nclass=16"

# Uncomment the following lines to visualize the LR predictions,
# HR predictions, or scale attentions of HRDA:
#python -m tools.test ${CONFIG_FILE} ${CHECKPOINT_FILE} --show-dir ${SHOW_DIR}_LR --opacity 1 --hrda-out LR
#python -m tools.test ${CONFIG_FILE} ${CHECKPOINT_FILE} --show-dir ${SHOW_DIR}_HR --opacity 1 --hrda-out HR
#python -m tools.test ${CONFIG_FILE} ${CHECKPOINT_FILE} --show-dir ${SHOW_DIR}_ATT --opacity 1 --hrda-out ATT
