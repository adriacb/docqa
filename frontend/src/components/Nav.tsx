"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { FileSearch, Upload, BookOpen, BarChart2, MessageSquare } from "lucide-react";

const links = [
  { href: "/chat", label: "Chat", icon: MessageSquare },
  { href: "/", label: "Búsqueda", icon: FileSearch },
  { href: "/ingest", label: "Ingesta", icon: Upload },
  { href: "/documents", label: "Documentos", icon: BookOpen },
  { href: "/benchmark", label: "Benchmark", icon: BarChart2 },
];

export default function Nav() {
  const pathname = usePathname();
  return (
    <nav className="border-b border-zinc-800 bg-zinc-900">
      <div className="mx-auto max-w-7xl px-4 flex items-center gap-6 h-14">
        <span className="font-semibold text-zinc-100 mr-4">DocQA</span>
        {links.map(({ href, label, icon: Icon }) => (
          <Link
            key={href}
            href={href}
            className={`flex items-center gap-1.5 text-sm px-3 py-1.5 rounded-md transition-colors ${
              pathname === href
                ? "bg-zinc-700 text-white"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800"
            }`}
          >
            <Icon size={15} />
            {label}
          </Link>
        ))}
      </div>
    </nav>
  );
}
