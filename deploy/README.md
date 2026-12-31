# Deployment

Machine image, GPU server setup and CI.

Never commit keys, certificates or secrets. The scripts here create them on the machine that uses them.

## GPU server

One command, run on your own computer, sets up a rented server and starts `regraft-server` on it:

```
deploy/gpu-server/up.sh root@203.0.113.7 -p 22011 -i ~/.ssh/id_ed25519
```

It sends your last commit over SSH, builds it there, starts the server, and opens 10 sessions to check that each one gets the GPU address `0x300000000000`. Then it connects once from your computer and prints the settings the shim needs. Run it once for each server. Running it again updates the server, and ends its sessions.

**The rented server needs:**

- Ubuntu or Debian on x86_64, with root access over SSH
- an NVIDIA driver with CUDA 12.4 or later
- TCP port 7443 open to the internet

**To recover between two servers, both need the same GPU model and driver version.** Compare the `gpu`, `driver` and `cuda` values the script prints for each.

**Your computer needs** `bash`, `git`, `ssh`, `openssl` and Python 3.9 or later.

### Windows

Run it in [WSL](https://learn.microsoft.com/windows/wsl/install), which `wsl --install` sets up with Ubuntu. Then, in the Ubuntu window:

1. Install the tools: `sudo apt update && sudo apt install -y git openssh-client openssl python3`
2. Clone this repo there, in your Linux home folder and not under `/mnt/c`.
3. Copy your SSH key there. SSH refuses keys under `/mnt/c`, because every user appears able to read them:

   ```
   mkdir -p ~/.ssh && cp /mnt/c/Users/YOU/.ssh/id_ed25519 ~/.ssh/ && chmod 600 ~/.ssh/id_ed25519
   ```

`~/.regraft/` is then in your Linux home folder too. Git Bash is not tested.

### RunPod

- Add `7443` to the exposed TCP ports. RunPod gives it another public port, which the script reads from the pod. If it cannot, copy the address from **Connect > Direct TCP Ports** and pass it with `--address HOST:PORT`.
- Use the SSH command for the public IP address. The `ssh.runpod.io` one cannot run this script.
- The public port changes when a pod restarts. Delete the old entry in `~/.regraft/servers/` and run the script again.

### What is stored where

| Where | What |
| --- | --- |
| Your computer, `~/.regraft/` | Your secret, each server's address and CA certificate, and `ca.pem` with all the CA certificates |
| The server, `/opt/regraft/` | The server's private key, the secrets it accepts, the program and its log |

Each server makes its own CA, signs one certificate valid for 30 days, and deletes the CA key. No private key leaves the machine that made it. To forget a server, delete its folder in `~/.regraft/servers/`.

Anyone who can reach port 7443 can use up sessions for a few seconds at a time without a secret, so limit the port to known addresses if your provider has a firewall.

### Stopping and killing it

On the server:

```
/opt/regraft/regraft-ctl stop     # killed at once, stays down
/opt/regraft/regraft-ctl crash    # killed at once, back a second later without its sessions
/opt/regraft/regraft-ctl start
/opt/regraft/regraft-ctl status
```

The log is `/opt/regraft/server.log`.

## Virtax

`machine/Dockerfile` builds two images:

| Image | Contents |
| --- | --- |
| `regraft-machine` | Debian with the shim installed as `libcuda.so.1`, and the demo program `transformer`. No keys or secrets |
| `regraft-guest` | The guest service, a single static file |

`virtax/cluster.toml.in` shows how a cluster gets the guest service. A machine needs these options besides its network:

```
vx machine create DISK --service regraft-guest \
    --file /run/secrets/regraft-ca.pem=STORE/CA --file /run/secrets/regraft-secret=STORE/SECRET:0400 \
    --env REGRAFT_SERVERS=203.0.113.7:7443,203.0.113.8:7443 ...
```

`STORE` is a Virtax secret store that holds `ca.pem` and `secret` from `~/.regraft/`. After `vx machine capture`, run `vx point wait` before using the point. The guest service logs every hook to `/run/regraft/guest.log` in the machine.

### Tests

These need a throwaway Ubuntu 24.04 server with `/dev/kvm`, Docker, Rust, a C compiler, 20 GB of free disk and `sudo` without a password. The **Virtax** workflow runs them on a GitHub runner. None of them uses a GPU.

```
deploy/virtax/install.sh ~/virtax    # Virtax, both images and the firewall rules machines need
source ~/virtax/env.sh
deploy/virtax/check.sh               # all three hooks reach the shim, and a program carries on through them
deploy/virtax/forks.sh --stand-in    # forks after the servers they used are gone, with the hooks and without
deploy/virtax/gpu.sh --stand-in      # training with a point and one fork
```

All three run `regraft-server` on the CPU driver from `tests/standin/`, so they show how points and forks behave, not that a real GPU works.

`install.sh` keeps the images in a registry without a password. Only the server itself can reach it, and the script stops if port 5000 answers on the server's own address.

### On rented GPUs

The **Rented GPU** workflow runs one of two tests from Virtax machines on a GitHub runner. It starts only by hand.

| Test | Servers | What it does |
| --- | --- | --- |
| `forks` | 3 | Trains on server 1 and kills it, carries on on server 2, takes a point, kills server 2, and carries on on server 3 in the machine and in four forks. Then the same without the hooks, and once more without the hooks while the copied connection still works for the original. Last, it measures recovery time against the length of the log |
| `gpu` | 1 or more | Trains, takes a point and starts one fork |

Every copy must end with the weights of an undisturbed run. For `forks`, the three servers need the same GPU model, driver and CUDA version, and the test stops early if they differ.

1. Set up each server with `up.sh`, as above, and with `--github`:

   ```
   deploy/gpu-server/up.sh --github root@203.0.113.7 -p 22011 -i ~/.ssh/id_ed25519
   ```

   TCP port 7443 and SSH must be open to every address, because each GitHub runner has another one. Use the SSH command for the server's own IP address, not one through a provider's SSH proxy. If `~/.regraft/servers/` still has the folder of a server that is gone, delete it.
2. Give the settings to GitHub, with [`gh`](https://cli.github.com) signed in as you:

   ```
   deploy/gpu-server/github.sh set
   ```

   Without `gh`, `github.sh files` writes one file for each secret. Paste each into **Settings > Secrets and variables > Actions > New repository secret**, under the file's name. Do not put these values anywhere else.
3. Open **Actions > Rented GPU > Run workflow**, keep the branch `main`, and choose the test. The second step stops the run early if a server cannot be reached or controlled.
4. Afterwards, run `deploy/gpu-server/github.sh delete`, or delete the secrets on the same settings page. When you no longer rent any server that knows them, also delete `~/.regraft/`, so that `up.sh` makes a new secret and key for the next.

GitHub encrypts these secrets, does not give them to pull requests from forks, and hides them in logs. The scripts also hide each server's address on its own. Anyone who can push to the repository can still write a workflow that uses the secrets, which is the reason for step 4. They let someone run GPU work on servers that know them, and start and stop `regraft-server` there. The SSH key from `--github` can do nothing else: the server runs only `regraft-ctl` for it.

**To stop the servers by hand,** for example to show it, run the test on an Ubuntu server of your own as under [Tests](#tests), without `REGRAFT_CONTROL`:

```
cd ~/.regraft/github    # from github.sh files
export REGRAFT_SERVERS="$(<REGRAFT_SERVERS)" REGRAFT_CA="$(<REGRAFT_CA)" REGRAFT_SECRET="$(<REGRAFT_SECRET)"
TRAINING="--steps 6000 --log-every 10" ~/regraft/deploy/virtax/forks.sh hooks
```

It prints `NOW STOP SERVER 1` and waits until that server no longer answers. It also prints the losses as they happen.
