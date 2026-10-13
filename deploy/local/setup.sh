#!/usr/bin/env bash
# Organizer Linux setup. The builder is a separate libvirt VM, never a host Docker socket.
set -euo pipefail
umask 077
ARENA_SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CHESS_LOCAL_ROOT="${CHESS_LOCAL_ROOT:-$ARENA_SOURCE/data/local}"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'Use an x86_64 Linux organizer host.' >&2; exit 1; }
for tool in python3 git docker ssh virsh virt-install cloud-localds qemu-img curl sha256sum rg; do
    command -v "$tool" >/dev/null || { echo "Install required tool: $tool (see deploy/local/README.md)" >&2; exit 1; }
done
[[ -z "${DOCKER_HOST:-}" ]] || { echo 'Unset DOCKER_HOST; the arena runtime must use the local daemon.' >&2; exit 1; }
docker info >/dev/null
mkdir -p "$CHESS_LOCAL_ROOT"
python3 -m venv "$CHESS_LOCAL_ROOT/venv"
"$CHESS_LOCAL_ROOT/venv/bin/pip" install -r "$ARENA_SOURCE/requirements.lock" 'huggingface_hub==2.2.0'
"$CHESS_LOCAL_ROOT/venv/bin/pip" install --no-deps -e "$ARENA_SOURCE"

# A clean CPU-only converter checkout, pinned to the same source as the Pod runtime.
CONVERTER_REVISION=097cf33d9499b1eade67d51e16d7c75427e7b267
if [[ ! -d "$CHESS_LOCAL_ROOT/converter/.git" ]]; then
    git init "$CHESS_LOCAL_ROOT/converter"
    git -C "$CHESS_LOCAL_ROOT/converter" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
[[ -z "$(git -C "$CHESS_LOCAL_ROOT/converter" status --porcelain)" ]] || { echo 'Converter checkout is dirty; preserve it and use a clean checkout.' >&2; exit 1; }
git -C "$CHESS_LOCAL_ROOT/converter" fetch --depth 1 origin "$CONVERTER_REVISION"
git -C "$CHESS_LOCAL_ROOT/converter" checkout --detach "$CONVERTER_REVISION"
"$CHESS_LOCAL_ROOT/venv/bin/pip" install -r "$CHESS_LOCAL_ROOT/converter/requirements/requirements-convert_lora_to_gguf.txt"
"$CHESS_LOCAL_ROOT/venv/bin/pip" install -r "$ARENA_SOURCE/requirements.lock"
"$CHESS_LOCAL_ROOT/venv/bin/pip" freeze > "$CHESS_LOCAL_ROOT/conversion-environment.txt"

BUILDER_KEY="$CHESS_LOCAL_ROOT/builder-key"
if [[ ! -f "$BUILDER_KEY" ]]; then
    ssh-keygen -q -t ed25519 -N '' -f "$BUILDER_KEY" -C chess-builder
fi
BUILDER_VM="${CHESS_BUILDER_VM:-chess-builder}"
BUILDER_DISK="/var/lib/libvirt/images/$BUILDER_VM.qcow2"
VM_PUBLIC_KEY="$(cat "$BUILDER_KEY.pub")"
if ! virsh --connect qemu:///system dominfo "$BUILDER_VM" >/dev/null 2>&1; then
    IMAGE_NAME=noble-server-cloudimg-amd64.img
    IMAGE_URL=https://cloud-images.ubuntu.com/noble/current
    if [[ ! -f "$CHESS_LOCAL_ROOT/builder-image.sha256" ]]; then
        curl --fail --location "$IMAGE_URL/SHA256SUMS" -o "$CHESS_LOCAL_ROOT/SHA256SUMS"
        awk -v name="$IMAGE_NAME" '$2 == "*"name {print $1}' "$CHESS_LOCAL_ROOT/SHA256SUMS" > "$CHESS_LOCAL_ROOT/builder-image.sha256"
    fi
    [[ "$(wc -c < "$CHESS_LOCAL_ROOT/builder-image.sha256")" -eq 65 ]] || { echo 'Missing pinned cloud-image checksum.' >&2; exit 1; }
    if [[ ! -f "$CHESS_LOCAL_ROOT/$IMAGE_NAME" ]]; then
        curl --fail --location "$IMAGE_URL/$IMAGE_NAME" -o "$CHESS_LOCAL_ROOT/$IMAGE_NAME.partial"
        mv "$CHESS_LOCAL_ROOT/$IMAGE_NAME.partial" "$CHESS_LOCAL_ROOT/$IMAGE_NAME"
    fi
    printf '%s  %s\n' "$(cat "$CHESS_LOCAL_ROOT/builder-image.sha256")" "$CHESS_LOCAL_ROOT/$IMAGE_NAME" | sha256sum --check
    cat > "$CHESS_LOCAL_ROOT/user-data" <<EOF
#cloud-config
groups: [docker]
users:
  - name: builder
    groups: [sudo, docker]
    shell: /bin/bash
    sudo: ALL=(ALL) NOPASSWD:ALL
    ssh_authorized_keys:
      - $VM_PUBLIC_KEY
package_update: true
packages: [docker.io, openssh-server, iptables, iptables-persistent]
runcmd:
  - [systemctl, enable, --now, docker]
EOF
    printf 'instance-id: %s\nlocal-hostname: %s\n' "$BUILDER_VM" "$BUILDER_VM" > "$CHESS_LOCAL_ROOT/meta-data"
    cloud-localds "$CHESS_LOCAL_ROOT/seed.iso" "$CHESS_LOCAL_ROOT/user-data" "$CHESS_LOCAL_ROOT/meta-data"
    sudo install -m 0600 "$CHESS_LOCAL_ROOT/$IMAGE_NAME" "$BUILDER_DISK"
    sudo qemu-img resize "$BUILDER_DISK" "${CHESS_BUILDER_DISK_GB:-40}G"
    sudo install -m 0644 "$CHESS_LOCAL_ROOT/seed.iso" "/var/lib/libvirt/images/$BUILDER_VM-seed.iso"
    virt-install --connect qemu:///system --name "$BUILDER_VM" --memory "${CHESS_BUILDER_MEMORY_MB:-4096}" \
        --vcpus "${CHESS_BUILDER_CPUS:-2}" --import --os-variant ubuntu24.04 \
        --disk "path=$BUILDER_DISK,format=qcow2" \
        --disk "path=/var/lib/libvirt/images/$BUILDER_VM-seed.iso,device=cdrom" \
        --network network=default --graphics none --noautoconsole
fi
if [[ "$(virsh --connect qemu:///system domstate "$BUILDER_VM")" != running ]]; then
    virsh --connect qemu:///system start "$BUILDER_VM"
fi
BUILDER_IP=''
for attempt in $(seq 1 120); do
    BUILDER_IP="$(virsh --connect qemu:///system domifaddr "$BUILDER_VM" --source lease | awk '/ipv4/ {split($4,ip,"/"); print ip[1]; exit}')"
    [[ -n "$BUILDER_IP" ]] && break
    sleep 2
done
[[ -n "$BUILDER_IP" ]] || { echo 'No DHCP address for the builder VM.' >&2; exit 1; }
BUILDER_SSH=(ssh -i "$BUILDER_KEY" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=2 "builder@$BUILDER_IP")
for attempt in $(seq 1 120); do
    if "${BUILDER_SSH[@]}" 'test -f /var/lib/cloud/instance/boot-finished && docker info >/dev/null' 2>/dev/null; then break; fi
    sleep 2
done
"${BUILDER_SSH[@]}" 'docker info >/dev/null'
if [[ -n "${CHESS_BUILDER_BASE_IMAGES:-}" ]]; then
    # File lines: Dockerfile-tag immutable-image-reference@sha256:...
    while read -r image_tag image_ref extra; do
        [[ -z "$image_tag" || "$image_tag" == \#* ]] && continue
        [[ "$image_ref" =~ ^[a-zA-Z0-9./:_-]+@sha256:[0-9a-f]{64}$ && "$image_tag" =~ ^[a-zA-Z0-9./:_-]+$ && -z "${extra:-}" ]] || { echo 'Invalid pinned base-image line.' >&2; exit 1; }
        "${BUILDER_SSH[@]}" "docker pull '$image_ref' && docker tag '$image_ref' '$image_tag'"
    done < "$CHESS_BUILDER_BASE_IMAGES"
fi
# Offline builds, including FROM resolution: block new guest egress after preloading bases.
"${BUILDER_SSH[@]}" 'sudo iptables -C OUTPUT -o lo -j ACCEPT 2>/dev/null || sudo iptables -A OUTPUT -o lo -j ACCEPT; sudo iptables -C OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT 2>/dev/null || sudo iptables -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT; sudo iptables -P OUTPUT DROP; sudo ip6tables -P OUTPUT DROP; sudo netfilter-persistent save'
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"
cat > "$CHESS_LOCAL_ROOT/builder-ssh.conf" <<EOF
Host $BUILDER_VM
    HostName $BUILDER_IP
    User builder
    IdentityFile $BUILDER_KEY
    IdentitiesOnly yes
    BatchMode yes
    StrictHostKeyChecking yes
EOF
if ! rg -F "Include $CHESS_LOCAL_ROOT/builder-ssh.conf" "$HOME/.ssh/config" >/dev/null 2>&1; then
    # Include goes first, before any wildcard Host rules.
    if [[ -f "$HOME/.ssh/config" ]]; then cp "$HOME/.ssh/config" "$CHESS_LOCAL_ROOT/ssh-config.before"; fi
    { printf 'Include %s\n' "$CHESS_LOCAL_ROOT/builder-ssh.conf"; cat "$CHESS_LOCAL_ROOT/ssh-config.before" 2>/dev/null || true; } > "$HOME/.ssh/config"
    chmod 600 "$HOME/.ssh/config"
fi
echo "Local environment ready. Set CHESS_BUILDER_URL=ssh://builder@$BUILDER_VM"
echo 'Copy RunPod local-config.json, configure full SSH, then start deploy/local/tunnel.sh.'
echo 'After publishing adapter checkpoint revisions, run deploy/local/download_configs.py.'
