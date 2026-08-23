#!/bin/bash
# 等待 $1 这个锁目录消失（即当前队列跑完），然后启动 k8_rest.sh $2
WAITLOCK=$1; TASK=$2
echo "接力等待中：锁 $WAITLOCK 释放后启动 k8_rest.sh $TASK  ($(date '+%F %T'))"
while [ -d "$WAITLOCK" ]; do sleep 60; done
echo "锁已释放，启动 $TASK  ($(date '+%F %T'))"
cd /root/autodl-tmp/ECP && bash k8_rest.sh "$TASK"
