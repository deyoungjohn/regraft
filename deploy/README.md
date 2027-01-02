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

### Vast.ai

Vast.ai gives port 7443 another public port on an address that several customers share, so the SSH host with `:7443` is wrong there.

1. Add your public SSH key to your Vast.ai account first. It applies only to instances that you rent afterwards.
2. When you rent, use an Ubuntu or Debian image with the SSH launch mode, and add `-p 7443:7443` to the Docker options.
3. On the running instance, note two things:
   - the **Direct SSH** command, under the SSH icon. Do not use the **Proxy SSH** one.
   - the public port, under **IP Port Info**. In `203.0.113.7:31289 -> 7443/tcp` it is 31289.
4. Give both to the script. The port after `-p` is the one for SSH:

   ```
   deploy/gpu-server/up.sh --address 203.0.113.7:31289 root@203.0.113.7 -p 31022 -i ~/.ssh/id_ed25519
   ```

Without `--address`, the script tries to read the address from the instance. `up.sh --github --address` has set up three servers with RTX 3090s on Vast.ai. Reading the address has not been tried there.

### What is stored where

| Where | What |
| --- | --- |
| Your computer, `~/.regraft/` | Your secret, each server's address and CA certificate, and `ca.pem` with all the CA certificates |
| The server, `/opt/regraft/` | The server's private key, the secrets it accepts, the program and its log. The program runs as the user `regraft`, which can read these but write only to `cache/`, where NVIDIA's driver keeps compiled GPU code |

Each server makes its own CA, signs one certificate valid for 30 days, and deletes the CA key. No private key leaves the machine that made it. To forget a server, delete its folder in `~/.regraft/servers/`.

Without a secret, nobody who reaches port 7443 gets a session or GPU memory. A flood of connections can still slow the server down, so limit the port to known addresses if your provider has a firewall.

### Replacing the secret

A server accepts every secret it was ever given. If yours may have leaked, for example with a point of a running machine or with a server that you gave back:

1. Delete `~/.regraft/secret`, and the folders in `~/.regraft/servers/` of servers that you no longer rent.
2. Run `up.sh --only-this-secret` for each server that you keep. It makes a new secret, and the server forgets all others. This also ends its sessions, and other people's secrets stop working too.
3. Give the new `secret` and `ca.pem` to your machines.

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

These need a throwaway Ubuntu 24.04 server with `/dev/kvm`, Linux 6.17 or later (`linux-generic-hwe-24.04`), Docker, Rust, a C compiler, 20 GB of free disk and `sudo` without a password. WSL cannot run them, because Virtax builds a kernel module and WSL's kernels are too old for it or lack an option it needs. The **Virtax** workflow runs them on a GitHub runner. None of them uses a GPU.

```
deploy/virtax/install.sh ~/virtax    # Virtax, both images and the firewall rules machines need
source ~/virtax/env.sh
deploy/virtax/check.sh               # all three hooks reach the shim, and a program carries on through them
deploy/virtax/forks.sh --stand-in    # forks after the servers they used are gone, with the hooks and without
deploy/virtax/gpu.sh --stand-in      # training with a point and one fork
deploy/virtax/copied.sh              # packets that a fork sends on a copied connection do not reach the server
```

The first three run `regraft-server` on the CPU driver from `tests/standin/`, so they show how points and forks behave, not that a real GPU works.

`install.sh` keeps the images in a registry without a password. Only the server itself can reach it, and the script stops if port 5000 answers on the server's own address.

### On rented GPUs

The **Rented GPU** workflow runs one of three tests from Virtax machines on a GitHub runner. It starts only by hand.

| Test | Servers | What it does |
| --- | --- | --- |
| `forks` | 3 | Trains on server 1 and kills it, carries on on server 2, takes a point, kills server 2, and carries on on server 3 in the machine and in four forks. Then the same without the hooks, and once more without the hooks while the copied connection still works for the original. Last, it measures recovery time against the length of the log |
| `film` | 3 | The first case of `forks`, but it asks you to stop the servers. See below |
| `gpu` | 1 or more | Trains, takes a point and starts one fork |

Every copy must end with the weights of an undisturbed run. For `forks`, the three servers need the same GPU model, driver and CUDA version, and the test stops early if they differ.

1. **First delete the folder of every server you no longer rent** from `~/.regraft/servers/`, or the test will try to reach it: `rm -r ~/.regraft/servers/*` if all of them are gone.
2. Set up each server with `up.sh`, as above, and with `--github`. On Vast.ai, add `--address` too:

   ```
   deploy/gpu-server/up.sh --github root@203.0.113.7 -p 22011 -i ~/.ssh/id_ed25519
   ```

   TCP port 7443 and SSH must be open to every address, because each GitHub runner has another one. Use the SSH command for the server's own IP address, not one through a provider's SSH proxy.
3. Give the settings to GitHub, with [`gh`](https://cli.github.com) signed in as you:

   ```
   deploy/gpu-server/github.sh set
   ```

   In a clone of your own fork, put `GH_REPO=YOU/regraft` before the command, so that `gh` cannot choose the original repository.

   Without `gh`, `github.sh files` writes one file for each secret. Paste each into **Settings > Secrets and variables > Actions > New repository secret**, under the file's name. Do not put these values anywhere else.
4. Open **Actions > Rented GPU > Run workflow**, keep the branch `main`, and choose the test. The second step stops the run early if a server cannot be reached or controlled.
5. Afterwards, run `deploy/gpu-server/github.sh delete`, or delete the secrets on the same settings page. When you no longer rent any server that knows them, also delete `~/.regraft/`, so that `up.sh` makes a new secret and key for the next.

GitHub encrypts these secrets, does not give them to pull requests from forks, and hides them in logs. The scripts also hide each server's address on its own. Anyone who can push to the repository can still write a workflow that uses the secrets, which is the reason for step 5. They let someone run GPU work on servers that know them, and start and stop `regraft-server` there. The SSH key from `--github` can do nothing else: the server runs only `regraft-ctl` for it.

The test waits up to 10 minutes for each recovery, and prints how long each one took. Over the internet, restoring a 37.6 MB checkpoint usually took 4 to 7 seconds, but twice 52 and 112.

**To stop the servers by hand,** for example to film it, choose `film`. Open the run's page and the step **Run the test**, which shows the losses as they come. When it prints `NOW STOP SERVER 1`, run this in a terminal of your own, with that server's SSH command. Later do the same for server 2:

```
ssh root@203.0.113.7 -p 31022 /opt/regraft/regraft-ctl stop
```

You have 5 minutes, but stop the server before the training ends, which takes at least 100 seconds. The servers count in the order that `github.sh set` prints.

To see it in a terminal instead of on GitHub's page, use an Ubuntu server of your own as under [Tests](#tests):

```
deploy/gpu-server/github.sh files    # where you ran up.sh. Copy ~/.regraft/github/ to the Ubuntu server
cd ~/.regraft/github
export REGRAFT_SERVERS="$(<REGRAFT_SERVERS)" REGRAFT_CA="$(<REGRAFT_CA)" REGRAFT_SECRET="$(<REGRAFT_SECRET)"
~/regraft/deploy/virtax/forks.sh hooks
```
