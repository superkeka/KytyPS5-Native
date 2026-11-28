import { addEventListener, callable, removeEventListener } from "@decky/api";

export type Mode = "steamos" | "ps5-once" | "ps5";

export interface Result {
  ok: boolean;
  message: string;
}

export interface OptionChoice {
  value: string;
  label: string;
}

export interface DriverOption {
  key: string;
  label: string;
  value: string;
  recommended: string;
  choices: OptionChoice[];
}

export interface BuildStatus {
  running: boolean;
  step: string;
  progress: number;
  ok: boolean | null;
  message: string;
  tail: string[];
  compiled: number;
  expected: number;
  elapsed: number;
}

export interface Status {
  kernel: string;
  installed: boolean;
  nextBoot: Mode;
  promote: boolean;
  offRequested: boolean;
  running: {
    driver: "ps5" | "stock" | "none";
    computeUnits: number;
    params: Record<string, string>;
    ps5RequestedThisBoot: boolean;
  };
  module: {
    present: boolean;
    kernel: string;
    sha256: string;
    problem: string;
    ready: boolean;
    persistentAllowed: boolean;
    lastOk: Record<string, string>;
  };
  candidate: { path?: string; source?: string; sha256?: string };
  attention: { kind?: "toolkit" | "install" | "tree" | "build"; action?: "fix" | ""; title?: string; detail?: string };
  requirements: { label: string; ok: boolean; detail: string }[];
  options: DriverOption[];
  lastBoot: Record<string, string>;
  escapeHatch: boolean;
  stockDriverInstalled: boolean;
  toolkitTreeReady: boolean;
  build: BuildStatus;
  log: string[];
}

export const getStatus = callable<[], Status>("get_status");
export const installGuard = callable<[], Result>("install_guard");
export const setMode = callable<[Mode], Result>("set_mode");
export const setOption = callable<[string, string], Result>("set_option");
export const resetOptions = callable<[], Result>("reset_options");
export const installCandidate = callable<[], Result>("install_candidate");
export const startBuild = callable<[], Result>("start_build");
export const fix = callable<[], Result>("fix");
export const switchOff = callable<[], Result>("switch_off");
export const getBuild = callable<[], BuildStatus>("get_build");
export const uninstall = callable<[], Result>("uninstall");
export const reboot = callable<[], Result>("reboot");

export function onBuildDone(cb: (b: BuildStatus) => void): () => void {
  const listener = addEventListener<[BuildStatus]>("bc250_gpu_driver_build_done", cb);
  return () => removeEventListener("bc250_gpu_driver_build_done", listener);
}
