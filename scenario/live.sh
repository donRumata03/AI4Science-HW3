#!/bin/bash
set -eu
cd /mnt/c/dev/Education/AI4Science-HW3
log(){ date "+%F %T $*" | tee -a scenario/journal.log; }
log "начало сценария"
for role in generator critic; do
 log "$role started"
 /mnt/c/dev/Education/AI4Science-Agent/.venv/Scripts/python.exe 'C:/dev/Education/AI4Science-Agent/bin/ai4science.py' run "$(cat scenario/roles/$role.md)" >scenario/run_${role}_1.log 2>&1
 if [ "$role" = generator ]; then file=bus/draft_1.md; who=генератор; else file=bus/review_1.md; who=критик; fi
 test -s "$file"
 echo "$(date -Is) $who $(sha256sum "$file")" >>bus/INDEX.md
 log "$role completed"
done
log "итог $(head -1 bus/review_1.md)"
