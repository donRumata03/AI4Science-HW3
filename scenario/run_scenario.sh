#!/usr/bin/env bash
# Сценарий «генератор — критик» без участия человека.
#
#   bash scenario/run_scenario.sh                         # обычный запуск
#   tmux new -d -s hw3 'bash scenario/run_scenario.sh'    # запуск, который переживает обрыв связи
#   tmux attach -t hw3                                    # вернуться к сеансу
#
# Роли по очереди пишут на общую шину bus/: генератор — draft_N.md, критик — review_N.md.
# Сценарий останавливается, когда критик принял черновик или исчерпаны раунды.
# Состояние хранится в scenario/state: прерванный сценарий при повторном запуске продолжается.
set -u
cd "$(dirname "$0")/.."

MODEL="${MODEL:-deepseek}"
MAX_ROUNDS="${MAX_ROUNDS:-3}"
BUS=bus
LOG=scenario/journal.log
STATE=scenario/state
mkdir -p "$BUS"

log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG"; }

# запись на шину регистрируется с контрольной суммой: по ней видно, кто и когда что написал
register() {
  local role="$1" file="$2"
  if [ -f "$file" ]; then
    local sum; sum="$(shasum -a 256 "$file" | cut -c1-16)"
    printf '%s | %s | %s | sha256 %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$role" "$file" "$sum" >> "$BUS/INDEX.md"
  else
    log "ошибка: роль «$role» не записала $file"
  fi
}

role() {   # role <имя> <раунд>
  local name="$1" round="$2" prev=$(( $2 - 1 ))
  local prompt; prompt="$(sed -e "s/{round}/$round/g" -e "s/{prev}/$prev/g" "scenario/roles/$name.md")"
  log "раунд $round: $name начал"
  ai4science run -m "$MODEL" "$prompt" > "scenario/run_${name}_${round}.log" 2>&1
  log "раунд $round: $name закончил, код $?"
}

round=1; step=generator
if [ -f "$STATE" ]; then
  read -r round step < "$STATE"
  [ "$round" = done ] && { log "сценарий уже завершён: $step"; exit 0; }
  log "продолжение после остановки: раунд $round, шаг $step"
else
  log "начало сценария: модель $MODEL, раундов не больше $MAX_ROUNDS"
fi

while [ "$round" -le "$MAX_ROUNDS" ]; do
  if [ "$step" = generator ]; then
    role generator "$round"
    register генератор "$BUS/draft_$round.md"
    step=critic; echo "$round $step" > "$STATE"
  fi
  role critic "$round"
  register критик "$BUS/review_$round.md"
  if head -1 "$BUS/review_$round.md" 2>/dev/null | grep -q '^ВЕРДИКТ: принято'; then
    log "итог: черновик принят в раунде $round"
    echo "done принято в раунде $round" > "$STATE"
    exit 0
  fi
  log "раунд $round: критик отклонил черновик"
  round=$(( round + 1 )); step=generator; echo "$round $step" > "$STATE"
done
log "итог: раунды исчерпаны, черновик не принят"
echo "done не принят за $MAX_ROUNDS раундов" > "$STATE"
exit 1
