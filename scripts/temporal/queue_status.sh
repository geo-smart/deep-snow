#!/bin/bash
# Status of the overnight queue: bash queue_status.sh
cd "$(dirname "$0")" && /mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python queue_status.py 2>/dev/null
