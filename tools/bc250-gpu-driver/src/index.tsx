import {
  ButtonItem,
  ConfirmModal,
  DropdownItem,
  Field,
  Focusable,
  PanelSection,
  PanelSectionRow,
  ProgressBarWithInfo,
  showModal,
  staticClasses,
  ToggleField,
} from "@decky/ui";
import { definePlugin, toaster } from "@decky/api";
import { CSSProperties, useCallback, useEffect, useRef, useState } from "react";
import { BsGpuCard } from "react-icons/bs";
import {
  fix,
  getStatus,
  Mode,
  onBuildDone,
  reboot,
  resetOptions,
  Result,
  setMode,
  setOption,
  startBuild,
  Status,
  switchOff,
  uninstall,
} from "./api";

const RED = "#e5484d";
const GREEN = "#4cc38a";
const AMBER = "#f5a524";

const small: CSSProperties = { fontSize: "12px", lineHeight: "16px", opacity: 0.85, whiteSpace: "pre-wrap" };
const banner = (color: string): CSSProperties => ({
  background: `${color}26`,
  borderLeft: `3px solid ${color}`,
  borderRadius: "4px",
  padding: "8px 10px",
  margin: "4px 0",
});
const dot = (color: string): CSSProperties => ({
  display: "inline-block",
  width: "9px",
  height: "9px",
  borderRadius: "50%",
  background: color,
  marginRight: "7px",
});

function askReboot(title: string, description: string) {
  showModal(
    <ConfirmModal
      strTitle={title}
      strDescription={description}
      strOKButtonText="Reboot now"
      strCancelButtonText="Later"
      onOK={() => reboot()}
    />,
  );
}

function ErrorText({ text }: { text: string }) {
  return <div style={{ ...small, color: RED, opacity: 1 }}>{text}</div>;
}

function BuildProgress({ s }: { s: Status }) {
  const b = s.build;
  return (
    <>
      <ProgressBarWithInfo
        nProgress={b.progress}
        indeterminate={b.progress <= 0}
        sOperationText={b.step ? b.step.charAt(0).toUpperCase() + b.step.slice(1) : "Starting…"}
      />
      <div style={small}>
        {b.compiled > 0 ? `Compiled ${b.compiled} of ~${b.expected} files · ` : ""}
        {Math.floor(b.elapsed / 60)}m {b.elapsed % 60}s
      </div>
    </>
  );
}

function Content() {
  const [s, setS] = useState<Status | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [advanced, setAdvanced] = useState(false);
  const alive = useRef(true);

  const refresh = useCallback(async () => {
    try {
      const st = await getStatus();
      if (alive.current) setS(st);
    } catch (e) {
      if (alive.current) setError(`The plugin backend did not answer: ${e}`);
    }
  }, []);

  useEffect(() => {
    alive.current = true;
    refresh();
    const timer = setInterval(refresh, s?.build.running ? 1000 : 3000);
    const off = onBuildDone((b) => {
      if (b.ok) {
        setError("");
        toaster.toast({ title: "BC-250 GPU Driver", body: "PS5 driver ready" });
      } else {
        setError(b.message || "The build failed.");
      }
      refresh();
    });
    return () => {
      alive.current = false;
      clearInterval(timer);
      off();
    };
  }, [refresh, s?.build.running]);

  /** Run a backend action; errors stay on screen in red, successes are quiet (or a toast). */
  const run = async (fn: () => Promise<Result>, okToast?: string): Promise<boolean> => {
    setBusy(true);
    let ok = false;
    try {
      const res = await fn();
      ok = res.ok;
      if (res.ok) {
        setError("");
        if (okToast) toaster.toast({ title: "BC-250 GPU Driver", body: okToast });
      } else {
        setError(res.message || "The action failed.");
      }
    } catch (e) {
      setError(String(e));
    }
    setBusy(false);
    await refresh();
    return ok;
  };

  if (!s) {
    return (
      <PanelSection>
        <PanelSectionRow>{error ? <ErrorText text={error} /> : <Field label="Loading…" />}</PanelSectionRow>
      </PanelSection>
    );
  }

  const running = s.running.driver;
  const nextPs5 = s.nextBoot !== "steamos";
  const ps5Session = running === "ps5";
  const switchOn = nextPs5 || (ps5Session && !s.offRequested);
  const keepAlways = s.nextBoot === "ps5" || s.promote;
  const a = s.attention;
  const building = s.build.running;
  const lastFailed =
    running !== "ps5" && !nextPs5 && (s.lastBoot.result === "fallback" || s.lastBoot.result === "failed");

  const toggle = async (on: boolean) => {
    if (on && ps5Session) {
      // switched back on while the PS5 driver still runs: nothing to reboot for
      await run(() => setMode(keepAlways ? "ps5" : "steamos"));
    } else if (on) {
      const mode: Mode = keepAlways ? "ps5" : "ps5-once";
      if (await run(() => setMode(mode))) {
        askReboot(
          "Reboot to use the PS5 driver?",
          mode === "ps5"
            ? "The next boot starts the PS5 driver. Once it has started successfully it is kept on every boot. If the screen stays black or the system freezes, hold the power button and turn it on again: it starts with the SteamOS driver."
            : "Only the next boot uses the PS5 driver; the one after it is back on the SteamOS driver. If the screen stays black or the system freezes, hold the power button and turn it on again: it starts with the SteamOS driver.",
        );
      }
    } else {
      if (await run(() => switchOff())) {
        if (ps5Session) askReboot("Back to the SteamOS driver?", "The next boot uses the SteamOS driver.");
      }
    }
  };

  const setKeep = async (always: boolean) => {
    if (always === keepAlways) return;
    if (always) await run(() => setMode("ps5"));
    else await run(() => setMode(ps5Session ? "steamos" : "ps5-once"));
  };

  let switchDescription: string;
  if (!s.module.ready) switchDescription = "Not available until the PS5 driver is built.";
  else if (ps5Session && s.nextBoot === "ps5") switchDescription = "On, every boot.";
  else if (ps5Session) switchDescription = "On for this boot only. The next boot uses the SteamOS driver.";
  else if (s.nextBoot === "ps5-once" && s.promote)
    switchDescription = "Starts on the next boot, then stays on every boot once it has worked.";
  else if (s.nextBoot === "ps5-once") switchDescription = "Starts on the next boot, for that boot only.";
  else switchDescription = "Off: the SteamOS driver is used.";

  const rebootNeeded = (!ps5Session && nextPs5) || (ps5Session && s.offRequested);

  return (
    <>
      <PanelSection>
        {a.title && (
          <PanelSectionRow>
            {building ? (
              <div style={banner(AMBER)}>
                <div style={{ fontWeight: "bold", marginBottom: "4px" }}>Building the PS5 driver…</div>
                <BuildProgress s={s} />
              </div>
            ) : (
              <Focusable
                style={banner(RED)}
                onActivate={() => a.action === "fix" && !busy && run(fix)}
                onClick={() => a.action === "fix" && !busy && run(fix)}
              >
                <div style={{ fontWeight: "bold", color: RED }}>⚠ {a.title}</div>
                <div style={small}>{a.detail}</div>
                {a.action === "fix" && (
                  <div style={{ ...small, marginTop: "4px", fontWeight: "bold", opacity: 1 }}>
                    {busy ? "Working…" : "Tap to fix"}
                  </div>
                )}
              </Focusable>
            )}
          </PanelSectionRow>
        )}

        {error && (
          <PanelSectionRow>
            <div style={banner(RED)}>
              <ErrorText text={error} />
            </div>
          </PanelSectionRow>
        )}

        {lastFailed && (
          <PanelSectionRow>
            <div style={banner(AMBER)}>
              <div style={small}>
                The last PS5-driver boot did not complete ({s.lastBoot.reason}). You are safely back on the SteamOS
                driver.
              </div>
            </div>
          </PanelSectionRow>
        )}

        <PanelSectionRow>
          <Field
            label="GPU driver in use"
            description={s.running.computeUnits ? `${s.running.computeUnits} compute units active` : undefined}
          >
            <span>
              <span style={dot(running === "ps5" ? GREEN : running === "stock" ? "#8b8d98" : RED)} />
              {running === "ps5" ? "PS5" : running === "stock" ? "SteamOS" : "None"}
            </span>
          </Field>
        </PanelSectionRow>

        <PanelSectionRow>
          <ToggleField
            label="PS5 driver"
            description={switchDescription}
            checked={switchOn}
            disabled={busy || building || !s.module.ready}
            onChange={toggle}
          />
        </PanelSectionRow>

        {switchOn && s.module.ready && (
          <PanelSectionRow>
            <DropdownItem
              label="Keep it"
              disabled={busy || building}
              rgOptions={[
                { data: false, label: ps5Session ? "Until reboot" : "Next boot only" },
                { data: true, label: "Every boot" },
              ]}
              selectedOption={keepAlways}
              onChange={(o) => setKeep(Boolean(o.data))}
            />
          </PanelSectionRow>
        )}

        {rebootNeeded && (
          <PanelSectionRow>
            <ButtonItem
              layout="below"
              disabled={busy || building}
              onClick={() =>
                askReboot(
                  "Reboot now?",
                  nextPs5 ? "The PS5 driver starts on the next boot." : "The next boot uses the SteamOS driver.",
                )
              }
            >
              {nextPs5 ? "Reboot to start the PS5 driver" : "Reboot to the SteamOS driver"}
            </ButtonItem>
          </PanelSectionRow>
        )}

        <PanelSectionRow>
          <div style={small}>
            Safe by design: if a boot with the PS5 driver freezes or the screen stays black, hold the power button and
            turn it on again. It starts with the SteamOS driver.
          </div>
        </PanelSectionRow>
      </PanelSection>

      <PanelSection>
        <PanelSectionRow>
          <ButtonItem layout="below" onClick={() => setAdvanced(!advanced)}>
            {advanced ? "Hide advanced" : "Advanced"}
          </ButtonItem>
        </PanelSectionRow>
      </PanelSection>

      {advanced && (
        <>
          <PanelSection title="PS5 driver">
            <PanelSectionRow>
              <Field label="Status" description={s.module.ready ? `Built for ${s.module.kernel}` : s.module.problem}>
                {s.module.ready ? "Ready" : s.module.present ? "Needs rebuild" : "Not built"}
              </Field>
            </PanelSectionRow>
            {s.lastBoot.result && (
              <PanelSectionRow>
                <Field label="Last PS5 boot" description={`${s.lastBoot.reason} · ${s.lastBoot.time}`}>
                  {s.lastBoot.result === "confirmed"
                    ? "Worked"
                    : s.lastBoot.result === "pending"
                      ? "Checking…"
                      : "Fell back"}
                </Field>
              </PanelSectionRow>
            )}
            {!a.title && (
              <PanelSectionRow>
                {building ? (
                  <BuildProgress s={s} />
                ) : (
                  <ButtonItem
                    layout="below"
                    disabled={busy || !s.toolkitTreeReady}
                    description="Builds the PS5 driver again for the running kernel (about 4 minutes)."
                    onClick={() => run(startBuild)}
                  >
                    Rebuild PS5 driver
                  </ButtonItem>
                )}
              </PanelSectionRow>
            )}
          </PanelSection>

          <PanelSection title="PS5 driver options">
            <PanelSectionRow>
              <div style={small}>Used from the next PS5-driver boot. After a change it is tested once before "Every boot".</div>
            </PanelSectionRow>
            {s.options.map((o) => (
              <PanelSectionRow key={o.key}>
                <DropdownItem
                  label={o.label}
                  description={o.value === o.recommended ? undefined : "Not the recommended value"}
                  disabled={busy || building}
                  rgOptions={o.choices.map((c) => ({
                    data: c.value,
                    label: c.value === o.recommended ? `${c.label} ★` : c.label,
                  }))}
                  selectedOption={o.value}
                  onChange={(opt) => {
                    if (opt.data !== o.value) run(() => setOption(o.key, String(opt.data)));
                  }}
                />
              </PanelSectionRow>
            ))}
            <PanelSectionRow>
              <ButtonItem layout="below" disabled={busy || building} onClick={() => run(resetOptions, "Options reset")}>
                Reset to recommended
              </ButtonItem>
            </PanelSectionRow>
          </PanelSection>

          <PanelSection title="KytyPS5 requirements">
            {s.requirements.map((r) => (
              <PanelSectionRow key={r.label}>
                <Field label={r.label} description={r.ok ? undefined : r.detail}>
                  <span style={{ color: r.ok ? GREEN : AMBER }}>{r.ok ? "✓" : "✗"}</span>
                </Field>
              </PanelSectionRow>
            ))}
            <PanelSectionRow>
              <div style={small}>
                The PS5 driver itself applies sched_policy=2, vm_update_mode=0, cwsr_enable=0 and its own options on
                every PS5 boot. The items above are not changed by this plugin.
              </div>
            </PanelSectionRow>
          </PanelSection>

          <PanelSection title="Log">
            <PanelSectionRow>
              <div style={small}>{s.log.length ? s.log.join("\n") : "Nothing yet."}</div>
            </PanelSectionRow>
            {s.build.tail.length > 0 && !building && (
              <PanelSectionRow>
                <div style={small}>{s.build.tail.join("\n")}</div>
              </PanelSectionRow>
            )}
            <PanelSectionRow>
              <ButtonItem
                layout="below"
                disabled={busy || building || !s.installed}
                description="Removes everything this plugin put in /etc. The SteamOS driver is used from the next boot."
                onClick={() =>
                  showModal(
                    <ConfirmModal
                      strTitle="Uninstall?"
                      strDescription="Removes the boot guard, the PS5 driver and its settings from /etc. The SteamOS driver is used from the next boot."
                      strOKButtonText="Uninstall"
                      bDestructiveWarning
                      onOK={() => run(uninstall, "Uninstalled")}
                    />,
                  )
                }
              >
                Uninstall
              </ButtonItem>
            </PanelSectionRow>
          </PanelSection>
        </>
      )}
    </>
  );
}

export default definePlugin(() => ({
  name: "BC-250 GPU Driver",
  titleView: <div className={staticClasses.Title}>BC-250 GPU Driver</div>,
  content: <Content />,
  icon: <BsGpuCard />,
}));
