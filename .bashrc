# bash port of .zshrc. Tools that are not installed are skipped.

# Do nothing in non-interactive shells
case $- in
    *i*) ;;
    *) return ;;
esac

########## Environment variables start ##########

export LANG=en_US.UTF-8

export PATH=/var/lib/snapd/snap/bin:$PATH
export PATH=$HOME/.cabal/bin:$PATH
export PATH=$HOME/.local/bin:$PATH
export PATH=$HOME/.local/sbin:$PATH
export PATH=$HOME/.cargo/bin:$PATH
export PATH=$HOME/.gem/ruby/2.7.0/bin:$PATH
export PATH=$HOME/.fzf/bin:$PATH
export PATH="${KREW_ROOT:-$HOME/.krew}/bin:$PATH"

export GOPATH="$HOME/.go"
export PATH="$GOPATH/bin:$PATH"

export PATH="${KREW_ROOT:-$HOME/.krew}/bin:$PATH"

########## renlog launch start ##########
# renlog launches a new shell, so do it as early as possible to shorten the
# startup time. `bash -i -c CMD` must run CMD, so it is left alone.

if [[ -z "${BASH_EXECUTION_STRING+x}" ]] && type -P renlog >/dev/null; then
    if [[ "$(ps -o comm= -p $PPID)" != "renlog" ]]; then
        exec renlog --log-level info log --renlog-dir "/tmp/renlog-${USER:-$(id -un)}" --cmd 'bash -l'
    fi
fi

########## renlog launch end ##########

########## Load machine specific settings start ##########

bashrc_dir="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
if [ -f "$bashrc_dir/secret_tokens" ]; then
    set -o allexport
    source "$bashrc_dir/secret_tokens"
    set +o allexport
fi

if [ -f "$bashrc_dir/machine_specific.bash" ]; then
    source "$bashrc_dir/machine_specific.bash"
fi

########## Load machine specific settings end ##########

########## bash-completion start ##########
if [[ -z "${BASH_COMPLETION_VERSINFO:-}" && -f /usr/share/bash-completion/bash_completion ]]; then
    source /usr/share/bash-completion/bash_completion
fi
########## bash-completion end ##########

########### google-cloud-sdk start ##########
if [ -f "${HOME}/google-cloud-sdk/path.bash.inc" ]; then
    echo "Found google-cloud-sdk."
    source "${HOME}/google-cloud-sdk/path.bash.inc"
fi
########### google-cloud-sdk end ##########

########### nvm start ##########
export NVM_DIR="$HOME/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"
[ -s "$NVM_DIR/bash_completion" ] && \. "$NVM_DIR/bash_completion"  # This loads nvm bash_completion
########### nvm end ##########

########## pyenv start ##########
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
if type -P pyenv >/dev/null; then
    eval "$(pyenv init -)"
fi
########## pyenv end ##########

export LD_LIBRARY_PATH=$HOME/.local/lib:$LD_LIBRARY_PATH

export CROPASS_PASS_DIR="$HOME/Dropbox/cropass-encrypted-passwords"

export MANPAGER='nvim +Man!'
# I don't use C-w
[ -t 0 ] && stty werase undef

export XDG_CACHE_HOME=$HOME/.cache
export XDG_CONFIG_HOME=$HOME/.config
export XDG_DATA_HOME=$HOME/.local/share

########## Environment variables end ##########

########## tmux start ##########

function tnew(){
    local current_dir=$(pwd)
    local d=$(basename "${current_dir}" | tr . _)
    tmux -2 new -s ${d}
}

alias ta='tmux -2 a -d -t'
alias tls='tmux ls'
alias tkill='tmux kill-session -t'

########## tmux end ##########

########## git start ##########

alias gl="git log --graph --date=short --pretty=\"format:%C(yellow)%h %C(cyan)%ad %C(green)%an%Creset%x09%s %C(red)%d%Creset\""
alias gs="git status"
alias gg="git log --graph --all --decorate=full"
alias gc="git checkout -b"
alias gf="git fetch --all"
alias gd="git diff"
alias gr="git remote -v"
alias gcm="git commit -m"

function glm(){
    local is_master=$(git branch | grep master)
    local is_main=$(git branch | grep main)
    local master_or_main=""
    if [ ! -z "${is_master}" ]; then
        master_or_main=master
    elif [ ! -z "${is_main}" ]; then
        master_or_main=main
    else
        echo "Cannot find master or main branch."
        return
    fi

    local backup_branch=${master_or_main}-backup-$(date "+%Y%m%d%M%S")
    git checkout ${master_or_main}
    git switch --create ${backup_branch}
    git branch -D ${master_or_main}
    git fetch origin ${master_or_main}
    git switch --create ${master_or_main} origin/${master_or_main}
}

function grm(){
    git fetch --all
    local is_master=$(git branch --all | grep upstream/master)
    local is_main=$(git branch --all | grep upstream/main)
    if [ ! -z "${is_master}" ]; then
        git rebase upstream/master
    elif [ ! -z "${is_main}" ]; then
        git rebase upstream/main
    else
        echo "Cannot find master or main branch."
    fi
}

function gwip(){
    git add -u && git commit -m "WIP" && git push origin "$(git rev-parse --abbrev-ref HEAD)"
}

function gp(){
    git push origin $(git rev-parse --abbrev-ref HEAD)
}

function gpf(){
    git push origin $(git rev-parse --abbrev-ref HEAD) --force-with-lease --force-if-includes
}

function git-backup(){
    local branchname=$(git rev-parse --abbrev-ref HEAD)
    local backup=${branchname}-backup-$(date "+%Y%m%d%M%S")
    git branch ${backup}
    git push origin ${backup}
    git checkout ${backup}
    git branch -D ${branchname}
}

########## git end ##########

########## bash miscellaneous start ###########

# Vim-style key-binding
set -o vi

# Without this readline rebinds ^V and ^W to the tty's special characters
bind 'set bind-tty-special-chars off'

# ^W で空白か / までを削除する
bind -m vi-insert '"\C-w": unix-filename-rubout'

# 補完で大文字と小文字を区別しない
bind 'set completion-ignore-case on'
# シンボリックリンクのディレクトリも補完時に末尾へ / を付ける
bind 'set mark-symlinked-directories on'
# 候補が複数あれば一度の Tab で一覧を出す
bind 'set show-all-if-ambiguous on'

# beep を無効にする
bind 'set bell-style none'

# フローコントロールを無効にする
[ -t 0 ] && stty -ixon

# Ctrl+D で bash を終了しない
IGNOREEOF=1000

shopt -s checkwinsize

# cd したら自動的に pushd する。重複したディレクトリは追加しない
# zsh のグローバル alias の代わりに cd ... と cd .... も使える
function cd() {
    local args=() arg old=$PWD i
    for arg in "$@"; do
        case $arg in
            ...) args+=(../..) ;;
            ....) args+=(../../..) ;;
            *) args+=("$arg") ;;
        esac
    done
    builtin cd "${args[@]}" || return
    [[ "$PWD" == "$old" ]] && return

    builtin pushd -n "$old" >/dev/null
    local stack
    mapfile -t stack < <(builtin dirs -l -p)
    for ((i = ${#stack[@]} - 1; i >= 1; i--)); do
        if [[ "${stack[i]}" == "$PWD" ]] || { ((i > 1)) && [[ "${stack[i]}" == "$old" ]]; }; then
            builtin popd -n "+$i" >/dev/null
        fi
    done
    return 0
}

########## bash miscellaneous end ###########

########## History start ###########
# bash itself never writes the history file (HISTFILE is unset). __hist_sync
# saves each command after replacing passwords with ******, then reloads the
# file, which also shares the history between running shells.

__hist_file=~/.bash_history
unset HISTFILE
# Exported so that a child `bash --norc` does not truncate the file to 500 lines
export HISTSIZE=100000000
export HISTFILESIZE=100000000
# Do not save commands starting with space, nor consecutive duplicates
HISTCONTROL=ignoreboth
# Empty but set: timestamps go to the file (which keeps multi-line commands in
# one piece) and are not shown by `history`
HISTTIMEFORMAT=''

read -r -d '' __hist_perl <<'PERL'
use strict; use warnings; use Fcntl ':flock';
my ($mode, $file) = @ARGV;
umask 077;
open(my $lock, '>', "$file.lock") or exit 1;

if ($mode eq 'add') {
    local $/; $_ = <STDIN>; s/\s+\z//;
    # Do not save if clearly unsafe
    exit if $_ eq '' || /eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+/ || /BEGIN .*PRIVATE KEY/;

    my $value = qr/"[^"]*"|'[^']*'|[^\s]+/;
    my $word = qr/PASS|PASSWORD|PASSWD|PASSPHRASE|SECRET|TOKEN|API_KEY|APIKEY|ACCESS_KEY/i;
    my $opt = qr/--(?:password|passwd|passphrase|secret|token|api-key|apikey|access-key)/i;
    s/((?:[A-Za-z0-9_]*_$word|$word(?=_)|password|passwd|passphrase|secret|token|api[_-]?key|access[_-]?key)(?:_[A-Za-z0-9_]*)?\s*=\s*)$value/$1******/ig;
    s/($opt(?:\s+|=))$value/$1******/ig;
    s/(Authorization:\s*Bearer\s+)[^"'\s]+/$1******/ig;
    s/(Bearer\s+)[A-Za-z0-9._~+\/=-]{16,}/$1******/g;
    if (/(^|\s)(docker\s+login|mysql|psql|redis-cli)(\s|$)/) {
        s/((?:-p|--password)(?:\s+|=))$value/$1******/ig;
    }

    flock($lock, LOCK_EX);
    open(my $out, '>>', $file) or exit 1;
    print $out '#', time, "\n$_\n";
    close $out;
} elsif ($mode eq 'dedupe') {
    # Keep only the newest copy of each command
    flock($lock, LOCK_EX);
    open(my $in, '<', $file) or exit;
    my (@entries, $stamped);
    while (my $line = <$in>) {
        if ($line =~ /^#\d+$/) { push @entries, [$line, '']; $stamped = 1; }
        elsif ($stamped) { $entries[-1][1] .= $line; }
        else { push @entries, ["#0\n", $line]; }
    }
    close $in;
    my %seen;
    my @kept = reverse grep { $_->[1] ne '' && !$seen{$_->[1]}++ } reverse @entries;
    exit if @kept == @entries && $stamped && $entries[0][0] ne "#0\n";
    open(my $out, '>', "$file.new") or exit 1;
    print $out @$_ for @kept;
    close $out or exit 1;
    rename "$file.new", $file;
}
PERL

function __hist_reload() {
    history -c
    [ -f "$__hist_file" ] && history -r "$__hist_file"
    __hist_last=$(history 1)
}

function __hist_sync() {
    local entry
    entry=$(history 1)
    # Nothing was added when the numbers are equal
    if [[ "$entry" != "$__hist_last" && "$entry" =~ ^\ *[0-9]+[\ \*]\ (.*)$ ]]; then
        perl -e "$__hist_perl" add "$__hist_file" <<<"${BASH_REMATCH[1]}"
    fi
    __hist_reload
}

if type -P perl >/dev/null; then
    perl -e "$__hist_perl" dedupe "$__hist_file"
    __hist_reload
else
    # Without perl passwords cannot be masked, so keep the history in memory only
    function __hist_sync() { :; }
fi

########## History end ###########

########## alias start ##########

alias v='nvim'

alias la='ls -al'
alias ll='ls -l'

alias rm='rm -i'
alias cp='cp -i'
alias mv='mv -i'

alias mkdir='mkdir -p'

alias find-grep='find . -name "*" -type f | xargs grep'

alias remove-color="sed 's/\x1b\[[0-9;]*m//g'"

# Enable alias after sudo
alias sudo='sudo '

########## alias end ##########

############ Copy stdout to clipboard start ############
# bash has no global alias. Use `cmd | C` instead of `cmd C`.

if type -P pbcopy >/dev/null; then
    # Mac
    alias C='pbcopy'
elif type -P xsel >/dev/null; then
    # Linux
    alias C='xsel --input --clipboard'
elif type -P putclip >/dev/null; then
    # Cygwin
    alias C='putclip'
fi

############ Copy stdout to clipboard end ############

########### OS specific settings start ##########

case ${OSTYPE} in
    darwin*)
        export CLICOLOR=1
        alias ls='ls -G -F'
        ;;
    linux*)
        alias ls='ls -F --color=auto'
        ;;
esac

########### OS specific settings end ##########

########## fzf start ##########
# Must come after `set -o vi`. ^R is fzf's own history widget.

[ -f ~/.fzf.bash ] && source ~/.fzf.bash

export FZF_TMUX=1
FZF_TMUX_OPTS='-p 95%'
FZF_CTRL_R_OPTS='--reverse'

function fzf-checkout-branch() {
  local branches branch
  branches=$(git branch --all | sed -e 's/\(^\* \|^  \)//g' | cut -d " " -f 1)
  branch=$(echo "$branches" | fzf-tmux -p 95% --reverse --preview "git show --color=always {}")

  [ -z "$branch" ] && return

  local local_branch create_origin_branch
  local_branch=$(echo "$branch" | sed -e "s:^remotes/::")
  create_origin_branch=$(echo "$branch" | sed -e "s:^remotes/origin/::")

  if [[ "${branch}" == "${local_branch}" ]]
  then
    git switch ${branch}
  elif [[ "${branch}" == "${create_origin_branch}" ]]
  then
    git switch --detach ${branch}
  else
    git switch --create ${create_origin_branch} ${branch}
  fi
}

# readline cannot run a command from `bind -x`, so ^] is a macro of two keys:
# the first fills the line, the second is accept-line only if a repo was chosen.
function ghq-fzf() {
  local root src
  root=$(ghq root)
  src=$(ghq list | fzf-tmux -p 95% --reverse --preview "ls -la ${root}/{} | tail -n+4 | awk '{print \$9\"/\"\$6\"/\"\$7 \" \" \$10}'")
  if [ -n "$src" ]; then
    printf -v READLINE_LINE 'cd %q' "${root}/${src}"
    READLINE_POINT=${#READLINE_LINE}
    bind -m vi-insert '"\C-x\C-a": accept-line'
  else
    bind -m vi-insert '"\C-x\C-a": redraw-current-line'
  fi
}

if type -P fzf-tmux >/dev/null; then
    bind -m vi-insert -x '"\C-v": fzf-checkout-branch'
    if type -P ghq >/dev/null; then
        bind -m vi-insert -x '"\C-x\C-g": ghq-fzf'
        bind -m vi-insert '"\C-x\C-a": redraw-current-line'
        bind -m vi-insert '"\C-]": "\C-x\C-g\C-x\C-a"'
    fi
fi

########## fzf end ##########

########## viewonnx start ##########

viewonnx() {
  local onnx=${1}

  if [ ! -f "${onnx}" ]; then
    echo ${onnx} not found
    return
  fi

  onnx2html=${HOME}/public-tools/onnx2html/onnx2html.sh
  if [ ! -f "${onnx2html}" ]; then
    echo "${onnx2html} not found"
    return
  fi

  local html_file=$(mktemp --suffix .html)
  ${onnx2html} "${onnx}" -o "${html_file}"

  if [ -x "$(command -v w3m)" ]; then
    w3m "${html_file}"
  fi

  echo "Opening ${html_file} ..."
}

########## viewonnx end ##########

########## Remove duplicated entry from PATH start ###########

PATH=$(printf '%s' "$PATH" | awk -v RS=: '!seen[$0]++ { printf "%s%s", sep, $0; sep = ":" }')

########## Remove duplicated entry from PATH end ###########

########## Remove /bin from PATH start ############

export PATH=$(echo $PATH | sed -e "s|:/bin:|:|g"):/bin

########## Remove /bin from PATH end ############

########## ssh-agent start #########

# Reuse the agent behind ~/.ssh/agent.sock if it is alive. Otherwise every shell
# would leave a new ssh-agent running.
function setup_ssh_agent() {
    local key=$1 agent_status
    SSH_AUTH_SOCK=$HOME/.ssh/agent.sock ssh-add -l >/dev/null 2>&1
    agent_status=$?
    # 0: has keys, 1: has no key, 2: cannot connect
    if [ "$agent_status" -le 1 ]; then
        export SSH_AUTH_SOCK=$HOME/.ssh/agent.sock
        unset SSH_AGENT_PID
    else
        eval "$(ssh-agent -s)" > /dev/null
    fi
    if ! ssh-add -l 2>/dev/null | grep -qF "$(ssh-keygen -lf "$key" | awk '{print $2}')"; then
        ssh-add "$key"
    fi
}

if type -P gpg >/dev/null && [[ "$(gpg --list-secret-keys | grep 3FB4269CA58D57F0326C1F7488737135568C1AC5 | wc -l)" == "1" ]]; then
    echo "Setup ssh-agent with gpg-agent because I found the gpg key."
    # gpg --export-ssh-key <key-id> to get the public key
    gpg-agent --daemon --enable-ssh-support
    export SSH_AUTH_SOCK="$(gpgconf --list-dirs agent-ssh-socket)"
else
    echo "Try setting up ssh-agent with ssh identification file because I cannot find the gpg key."
    if [[ -f ~/.ssh/id_rsa ]]; then
        echo "Setup ssh-agent with ~/.ssh/id_rsa."
        setup_ssh_agent ~/.ssh/id_rsa
    elif [[ -f ~/.ssh/id_ed25519 ]]; then
        echo "Setup ssh-agent with ~/.ssh/id_ed25519."
        setup_ssh_agent ~/.ssh/id_ed25519
    else
        echo "No ssh identification file found. Failed to start ssh-agent."
    fi
fi

# https://wiki.archlinux.org/title/GnuPG#Configure_pinentry_to_use_the_correct_TTY
export GPG_TTY=$(tty)
type -P gpg-connect-agent >/dev/null && gpg-connect-agent updatestartuptty /bye >/dev/null

########## ssh-agent end #########

########## ssh-agent and tmux start #########

# ~/.ssh/agent is the directory where OpenSSH >= 10.1 puts its sockets
agent="$HOME/.ssh/agent.sock"
if [ -S "$SSH_AUTH_SOCK" ]; then
    case $SSH_AUTH_SOCK in
    /tmp/*/agent.[0-9]*|"$HOME"/.ssh/agent/*)
        ln -snf "$SSH_AUTH_SOCK" $agent && export SSH_AUTH_SOCK=$agent
    esac
elif [ -S $agent ]; then
    export SSH_AUTH_SOCK=$agent
else
    echo "no ssh-agent"
fi

########## ssh-agent and tmux end #########

########## renlog start #########

# With RENLOG_PID empty this only defines the hook functions. They are installed
# in __prompt_command: renlog's DEBUG trap logs everything that is not exactly
# $PROMPT_COMMAND, so PROMPT_COMMAND has to stay a single command.
if [[ -n "${RENLOG_PID:-}" ]] && type -P renlog >/dev/null; then
    RENLOG_PID='' eval "$(renlog show-bash-rc)"
fi

renlog_view_last_cmd() {
    local last_log_file
    last_log_file=$(cat "${RENLOG_LAST_LOG_FILE}")
    if [ -f "${last_log_file}" ]; then
        nvim "${last_log_file}"
    else
        echo "No log file found."
    fi
}
bind -m vi-insert -x '"\e1": renlog_view_last_cmd'

renlog_gist_last_cmd() {
    local last_log_file
    last_log_file=$(cat "${RENLOG_LAST_LOG_FILE}")
    if [[ ! -e ${HOME}/akawashiro-pfn-tools/make-akawashiro-gist.sh ]]; then
        echo "Cannot find make-akawashiro-gist.sh"
        return
    fi
    "${HOME}/akawashiro-pfn-tools/make-akawashiro-gist.sh" "$(realpath "${last_log_file}")"
}
bind -m vi-insert -x '"\e2": renlog_gist_last_cmd'

########## renlog end #########

########## PROMPT start ##########

for f in /usr/lib/git-core/git-sh-prompt /usr/share/git/git-prompt.sh \
         /usr/share/git-core/contrib/completion/git-prompt.sh; do
    [ -f "$f" ] && source "$f" && break
done
unset f

if ! declare -F __git_ps1 >/dev/null; then
    function __git_ps1() {
        local branch
        branch=$(git symbolic-ref --short HEAD 2>/dev/null || git rev-parse --short HEAD 2>/dev/null) &&
            printf "$1" "$branch"
    }
fi

if ! declare -F renlog_bash_postexec >/dev/null; then
    function renlog_bash_postexec() { :; }
fi

function __prompt_command() {
    # Must be the first command because it reads $?
    renlog_bash_postexec

    if [[ -n "${__timer_start:-}" ]]; then
        local elapsed=$(((${EPOCHREALTIME/[.,]/} - __timer_start) / 1000))
        ((elapsed >= 10000)) && echo "${elapsed}ms"
        unset __timer_start
    fi

    __hist_sync
    __git_info=$(__git_ps1 '(%s)')

    if [[ -z "${__renlog_hooked:-}" ]] && declare -F renlog_bash_preexec >/dev/null; then
        __renlog_hooked=1
        trap 'renlog_bash_preexec' DEBUG
    fi
}

# PS0 is expanded just before a command runs. It prints nothing here and only
# records the start time.
__empty=''
PS0='${__empty:$((__timer_start=${EPOCHREALTIME/[.,]/},0)):0}'
PS1='\[\e[32m\][@\h]\[\e[0m\]\[\e[31m\]${__git_info}\[\e[0m\]\w\n$ '
unset PROMPT_COMMAND
PROMPT_COMMAND=__prompt_command

########## PROMPT end ##########

[ -f "$HOME/.local/bin/env" ] && . "$HOME/.local/bin/env"
