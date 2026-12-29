#!/bin/sh
# Usage: launch-with-residents.sh ATTEMPTS CHAT_ID COMPANION_ID... -- /absolute/mlx-serve [args...]
# The helper preloads companions while the launchd PID execs the native command.
set -eu

report() {
    printf 'resident preload: %s\n' "$1" >&2
}

native_target() {
    host=
    port=
    shift
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --host)
                [ -z "$host" ] && [ "$#" -ge 2 ] && [ "$2" = 127.0.0.1 ] || return 1
                host=$2
                shift
                ;;
            --port)
                [ -z "$port" ] && [ "$#" -ge 2 ] || return 1
                port=$2
                case "$port" in ''|0*|*[!0-9]*|??????*) return 1 ;; esac
                [ "$port" -le 65535 ] || return 1
                shift
                ;;
            --host=*|--port=*|--) return 1 ;;
        esac
        shift
    done
    [ -n "$host" ] && [ -n "$port" ]
}

owned_listener() {
    kill -0 "$pid" 2>/dev/null || return 1
    if ! listeners=$(/usr/sbin/lsof -b -nP -w -S 2 -iTCP:"$port" -sTCP:LISTEN -Fpn 2>/dev/null); then
        [ -z "$listeners" ] && return 1
        return 2
    fi
    # lsof includes a file-descriptor row before the address, even with -Fpn.
    if ! printf '%s\n' "$listeners" | /usr/bin/awk -v owner="p$pid" -v target="n$host:$port" '
        NR == 1 && $0 == owner { owned = 1 }
        NR == 2 && $0 ~ /^f[0-9]+$/ { socket = 1 }
        NR == 3 && $0 == target { loopback = 1 }
        END { exit !(NR == 3 && owned && socket && loopback) }
    '; then
        return 2
    fi
}

request() {
    path=$1
    limit=$2
    shift 2
    owned_listener || return "$?"
    /usr/bin/curl -q -fsS --noproxy '*' --max-time "$limit" --max-filesize 1048576 \
        "$@" -- "$base$path" 2>/dev/null || return 1
}

catalog_check() {
    printf '%s\n' "$catalog" | "$jq" -e --arg id "$1" "$2" >/dev/null 2>&1
}

ready_default() {
    catalog_check "$chat" '.data[0] | .id == $id and .loaded == true and .state == "ready"'
}

ready_companion() {
    catalog_check "$1" '[.data[] | select(.id == $id)] |
        length == 1 and (.[0] | .loaded == true and .state == "ready")'
}

wait_for_chat() {
    remaining=$attempts
    while [ "$remaining" -gt 0 ]; do
        kill -0 "$pid" 2>/dev/null || return 1
        if catalog=$(request /v1/models 2); then
            if ready_default; then
                return 0
            fi
            if catalog_check "$chat" '.data[0] | .id != $id and .loaded == true and .state == "ready"'; then
                report 'configured chat is not the ready default'
                return 1
            fi
        elif [ "$?" -eq 2 ]; then
            report 'listener ownership mismatch'
            return 1
        fi
        remaining=$((remaining - 1))
        if [ "$remaining" -gt 0 ]; then
            /bin/sleep 2
        fi
    done
    report 'chat readiness not observed'
    return 1
}


load_companion() {
    body=$("$jq" -nc --arg model "$1" '{model:$model,default:false}') || return 1
    reply=$(request /v1/load-model 90 -H 'Content-Type: application/json' --data-binary "$body") || return 1
    printf '%s\n' "$reply" | "$jq" -e --arg id "$1" \
        '.model | .id == $id and .loaded == true and .state == "ready"' >/dev/null 2>&1
}

preload() {
    jq=$(command -v jq) || { report 'jq unavailable'; return 1; }
    wait_for_chat || return 1
    for id do
        if ! catalog_check "$id" '[.data[] | select(.id == $id)] | length == 1'; then
            report 'companion is not uniquely listed in the model catalog'
            return 1
        fi
    done
    for id do
        if ready_companion "$id"; then
            continue
        fi
        if ! load_companion "$id"; then
            report 'companion load failed or unconfirmed'
            return 1
        fi
        if ! catalog=$(request /v1/models 2) || ! ready_default || ! ready_companion "$id"; then
            report 'companion readiness not confirmed'
            return 1
        fi
    done
    for id do
        if ! ready_companion "$id"; then
            report 'companion readiness not confirmed'
            return 1
        fi
    done
    report 'companions ready'
}

if [ "$#" -lt 5 ]; then
    report 'expected readiness attempts, chat and companion IDs, -- and a native command'
    exit 2
fi
attempts=$1
chat=$2
shift 2
case "$attempts" in ''|0*|*[!0-9]*|????*) attempts=0 ;; esac
if [ "$attempts" -lt 1 ] || [ "$attempts" -gt 150 ] || [ -z "$chat" ]; then
    report 'invalid readiness attempts or chat ID'
    exit 2
fi

companions=
for id do
    [ "$id" != -- ] || break
    case "$id" in
        ''|/*|*[!a-zA-Z0-9_./-]*) report 'expected a local companion model ID'; exit 2 ;;
    esac
    if [ "$id" = "$chat" ]; then
        report 'companion ID matches the default chat ID'
        exit 2
    fi
    companions="$companions $id"
    shift
done
if [ -z "$companions" ] || [ "$#" -lt 2 ] || [ "$1" != -- ]; then
    report 'expected companion IDs, -- and a native command'
    exit 2
fi
shift
case "$1" in
    /*) ;;
    *) report 'expected an absolute native executable'; exit 2 ;;
esac
if [ ! -x "$1" ] || ! native_target "$@"; then
    report 'expected an executable and one explicit loopback host and port'
    exit 2
fi
pid=$$
base=http://$host:$port
# Companion IDs were checked above. Word splitting is intentional.
preload $companions </dev/null &
exec "$@"
