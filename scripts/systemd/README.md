# Local logging with systemd user timers

Runs the loggers from a dedicated clone (`~/pass-caster-logger`) so their
commits never touch a working copy you're editing. The access code is read
from `~/dev/pass-caster/.env` (`WSDOT_ACCESS_CODE=...`), never copied.

    git clone git@github.com:mumblepins/pass-caster.git ~/pass-caster-logger
    mkdir -p ~/.config/systemd/user
    cp ~/pass-caster-logger/scripts/systemd/pass-*.{service,timer} ~/.config/systemd/user/
    systemctl --user daemon-reload
    systemctl --user enable --now pass-logger.timer pass-scrape.timer
    loginctl enable-linger "$USER"     # keep timers running when logged out

Check: `systemctl --user list-timers 'pass-*'`, `journalctl --user -u pass-logger -n 50`.

- pass-logger: every 15 min (:08 :23 :38 :53). Pass log must succeed; NWS and
  WSDOT stations are best-effort (they save only when due, every ~3 h / ~1 h).
- pass-scrape: PassConditions daily at 10:17 UTC, merging new status changes.
- Persistent=true: a run missed while the machine was off happens at boot.
- The GitHub Actions logger's schedule is off; run it by hand from the Actions
  tab as a backup if this machine is down.
