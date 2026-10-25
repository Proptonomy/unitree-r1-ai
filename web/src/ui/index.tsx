// The viewer's small component set, after Proptonomy's @/components/ui contracts (docs/design-system/buttons.md):
// Button names its job (primary, secondary, ghost, danger); IconButton requires a label; SegmentedControl is a
// radiogroup for exactly one of 2-5 options; Card is a glass panel that folds. Copied, not imported: the viewer is
// a committed offline bundle, and HeroUI would add its own theme layer over a page that is always dark.
import { ChevronDown, type LucideIcon } from "lucide-react";
import { type ButtonHTMLAttributes, type ReactNode, forwardRef, useRef } from "react";
import { setFolded, uiStore } from "../lib/ui";
import { useStore } from "../lib/store";

export type ButtonVariant = "primary" | "secondary" | "ghost" | "danger";
type BtnProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: ButtonVariant; size?: "sm" | "md" };

export const Button = forwardRef<HTMLButtonElement, BtnProps>(function Button({ variant = "secondary", size = "sm", className, type, ...rest }, ref) {
  const cls = ["btn", variant === "secondary" ? "" : variant === "ghost" ? "btn-ghost" : variant, size === "md" ? "btn-lg" : "", className || ""].filter(Boolean).join(" ");
  return <button ref={ref} type={type || "button"} className={cls} {...rest} />;
});

type IconBtnProps = Omit<ButtonHTMLAttributes<HTMLButtonElement>, "children"> & { icon: LucideIcon; label: string; title?: string };
export function IconButton({ icon: I, label, title, className, ...rest }: IconBtnProps) {
  return (
    <button type="button" className={"icon " + (className || "")} aria-label={label} title={title ?? label} {...rest}>
      <I size={16} strokeWidth={1.75} aria-hidden />
    </button>
  );
}

export interface SegOption<T extends string> { value: T; label: string; title?: string; attrs?: Record<string, string> }
/** Exactly one of 2-5. Arrow keys move and select (the radiogroup contract); the selected segment is the tab stop. */
export function SegmentedControl<T extends string>({ options, value, onChange, label, id, disabled }: {
  options: SegOption<T>[]; value: T; onChange: (v: T) => void; label: string; id?: string; disabled?: boolean;
}) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  const sel = Math.max(0, options.findIndex((o) => o.value === value));
  const onKey = (e: React.KeyboardEvent) => {
    const fwd = e.key === "ArrowRight" || e.key === "ArrowDown", back = e.key === "ArrowLeft" || e.key === "ArrowUp";
    if (!fwd && !back) return;
    e.preventDefault();
    const i = (sel + (fwd ? 1 : -1) + options.length) % options.length;
    onChange(options[i].value);
    refs.current[i]?.focus();
  };
  return (
    <div className="seg" role="radiogroup" aria-label={label} id={id} onKeyDown={onKey}>
      {options.map((o, i) => (
        <button key={o.value} ref={(el) => { refs.current[i] = el; }} type="button" role="radio" aria-checked={o.value === value}
          tabIndex={i === sel ? 0 : -1} title={o.title} disabled={disabled} onClick={() => onChange(o.value)} {...o.attrs}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** A glass panel. With `fold`, its header has a collapse button (class "fold"; the card gets "folded"), remembered per browser. */
export function Card({ id, fold, title, titleTip, head, children, className, hidden, label, as: As = "section" }: {
  id: string; fold?: string; title?: ReactNode; titleTip?: string; head?: ReactNode; children: ReactNode; className?: string;
  hidden?: boolean; label?: string; as?: "section" | "aside";
}) {
  const folded = useStore(uiStore, (s) => !!(fold && s.folded[fold]));
  const bodyId = id + "Body";
  const name = typeof title === "string" ? title : label || "panel";
  return (
    <As id={id} className={["card glass", className, folded ? "folded" : ""].filter(Boolean).join(" ")} data-fold={fold} hidden={hidden} aria-label={label}>
      {(title || head || fold) && (
        <div className="cardhead">
          {title && <h2 className="eyebrow" title={titleTip}>{title}</h2>}
          {head}
          <span className="grow" />
          {fold && (
            <button type="button" className="icon fold" aria-expanded={!folded} aria-controls={bodyId}
              aria-label={(folded ? "Expand " : "Collapse ") + name.toLowerCase()} onClick={() => setFolded(fold, !folded)}>
              <ChevronDown size={16} strokeWidth={1.75} aria-hidden />
            </button>
          )}
        </div>
      )}
      <div className="cardbody" id={bodyId} hidden={folded}>{children}</div>
    </As>
  );
}

export function Kbd({ children }: { children: ReactNode }) { return <kbd>{children}</kbd>; }
