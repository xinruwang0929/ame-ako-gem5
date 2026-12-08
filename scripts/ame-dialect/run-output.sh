#!/usr/bin/env bash
# 由各算子的入口引用。用固定目录保存成功结果，失败时恢复上次成功运行。
ame_begin_run() {
    local output_root="$1"
    local slot="${AME_RUN_SLOT:-latest}"
    case "$slot" in
        latest|comparison/baseline|comparison/001|comparison/candidate) ;;
        *) printf '无效结果位置：%s\n' "$slot" >&2; return 2 ;;
    esac

    mkdir -p -- "$output_root" "$(dirname -- "$output_root/$slot")"
    exec {ame_run_lock}>"$output_root/.run.lock"
    flock "$ame_run_lock"
    run="$output_root/$slot"
    if [[ -L "$run" || ( -e "$run" && ! -d "$run" ) ]]; then
        printf '结果位置应为普通目录：%s\n' "$run" >&2
        return 2
    fi

    # 备份放在同一目录树，便于失败时直接移回。
    # Profile builds use a fresh per-case directory. Keep failed build logs there.
    if [[ "${AME_BUILD_ONLY:-0}" == 1 ]]; then
        mkdir -- "$run"
        printf 'Run directory: %s\n' "$run"
        exec > >(tee "$run/pipeline.log") 2>&1
        return
    fi

    ame_previous="$(mktemp -d "$(dirname -- "$run")/.previous-XXXXXX")"
    trap 'ame_finish_run "$?"' EXIT
    if [[ -d "$run" ]]; then
        mv -T -- "$run" "$ame_previous/result"
    fi
    mkdir -- "$run"
    ame_run_started=1
    printf 'Run directory: %s\n' "$run"
    exec > >(tee "$run/pipeline.log") 2>&1
}

ame_finish_run() {
    local status="$1"
    if (( status != 0 )); then
        if [[ "${ame_run_started:-0}" == 1 ]]; then
            local failed
            failed="$(dirname -- "$run")/.$(basename -- "$run").failed"
            # 只保留最近一次失败，方便对照旧的成功结果和新日志。
            rm -rf -- "$failed"
            mv -T -- "$run" "$failed" || return "$status"
            printf '本次运行失败，日志在 %s/pipeline.log\n' "$failed" >&2
        fi
        if [[ -d "$ame_previous/result" ]]; then
            mv -T -- "$ame_previous/result" "$run" || return "$status"
        fi
    fi
    rm -rf -- "$ame_previous"
    return "$status"
}
