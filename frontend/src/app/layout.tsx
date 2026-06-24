import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import Sidebar from "@/components/Sidebar";

const geist = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "DocQA — Multimodal RAG lab",
  description: "Búsqueda semántica, chat y benchmarking sobre documentos",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="es">
      <body className={`${geist.variable} ${geistMono.variable} font-sans antialiased h-screen flex overflow-hidden`}>
        <Sidebar />
        <main className="flex-1 min-w-0 h-screen overflow-hidden">{children}</main>
      </body>
    </html>
  );
}
