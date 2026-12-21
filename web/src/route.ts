import { useSyncExternalStore } from "react";

export interface Route {
  run?: string;
  page: "overview" | "atlas" | "specimen";
  key?: string;
  query: URLSearchParams;
}

function parse(hash: string): Route {
  const [path = "", search = ""] = hash.replace(/^#\/?/, "").split("?");
  const [run, page, key] = path.split("/").map(decodeURIComponent);
  return {
    run: run || undefined,
    page: page === "atlas" || page === "specimen" ? page : "overview",
    key,
    query: new URLSearchParams(search),
  };
}

const subscribe = (listener: () => void) => {
  window.addEventListener("hashchange", listener);
  return () => window.removeEventListener("hashchange", listener);
};

export function useRoute(): Route {
  return parse(useSyncExternalStore(subscribe, () => window.location.hash));
}

export function link(run: string, page?: "atlas" | "specimen", key?: string, query?: Record<string, string>) {
  const path = [run, page, key].filter((p): p is string => Boolean(p)).map(encodeURIComponent);
  const search = query && Object.keys(query).length ? `?${new URLSearchParams(query)}` : "";
  return `#/${path.join("/")}${search}`;
}
