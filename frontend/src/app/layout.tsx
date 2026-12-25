import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "LinkShield — Zero-Hour Phishing URL Triage",
  description:
    "Lexical-only phishing URL triage console with calibrated LightGBM + Character 1D-CNN ensemble scoring, TreeSHAP attributions, and domain-grouped leakage auditing.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrainsMono.variable}`}>
      <body className="min-h-screen bg-bg-main font-sans text-text-primary antialiased">
        {children}
      </body>
    </html>
  );
}
