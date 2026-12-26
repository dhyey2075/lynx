<script>
  import { cn } from "../utils.js";

  let {
    variant = "default",
    size = "default",
    class: className = "",
    type = "button",
    disabled = false,
    onclick,
    children,
    ...rest
  } = $props();

  const base =
    "inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-md text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-50 cursor-pointer";

  const variants = {
    default: "bg-primary text-primary-foreground shadow-xs hover:bg-primary/90",
    secondary:
      "bg-secondary text-secondary-foreground border border-border hover:bg-accent hover:text-accent-foreground",
    outline:
      "border border-input bg-background hover:bg-accent hover:text-accent-foreground",
    ghost: "hover:bg-accent hover:text-accent-foreground",
    destructive:
      "bg-destructive text-destructive-foreground shadow-xs hover:bg-destructive/90",
  };

  const sizes = {
    default: "h-8 px-3",
    sm: "h-7 px-2.5 text-[11.5px]",
    icon: "h-8 w-8 p-0",
  };
</script>

<button
  {type}
  {disabled}
  {onclick}
  class={cn(base, variants[variant] || variants.default, sizes[size] || sizes.default, className)}
  {...rest}
>
  {@render children?.()}
</button>
