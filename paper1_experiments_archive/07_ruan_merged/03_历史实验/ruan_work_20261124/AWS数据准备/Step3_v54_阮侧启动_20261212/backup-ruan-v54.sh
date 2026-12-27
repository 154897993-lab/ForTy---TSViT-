#!/usr/bin/env bash
set -u
root=$HOME/paper1-forty-v54
dest=s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon
export AWS_PAGER="" AWS_MAX_ATTEMPTS=5
cd "$root"
mkdir -p backups
until [[ -f source.ready ]]; do sleep 10; done
while true; do
    for run in DualSup14 DualSup15; do
        file="train/$run/last.pt"
        [[ -s "$file" ]] || continue
        link="backups/$run.snapshot"
        rm -f -- "$link"
        ln -- "$file" "$link" || continue
        read -r hash _ < <(sha256sum "$link")
        filename="backups/$run.last.sha256"
        if [[ "$(cat "$filename" 2>/dev/null)" != "$hash" ]]; then
            if aws s3 cp "$link" "$dest/$run/resume/$hash.pt" --only-show-errors --checksum-algorithm SHA256; then
                echo "$hash" > "$filename"
                printf '%s BACKUP_OK %s %s\n' "$(date -Is)" "$run" "$hash"
            fi
        fi
        rm -f -- "$link"
    done
    if [[ -s handoff/DualSup15/handoff.json ]]; then
        break
    fi
    sleep 60
done

