export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "") || "http://localhost:8000";

export const REQUEST_TIMEOUT_MS = 12_000;
export const MAX_URL_LENGTH = 2048;

export const PRIVACY_STATEMENT =
  "Your URL is sent to the LinkShield backend for lexical analysis. LinkShield does not open or contact the submitted destination.";

export const SAMPLE_TEST_URLS: ReadonlyArray<{ label: string; url: string }> = [
  {
    label: "Standard Docs URL",
    url: "https://example.com/docs/getting-started",
  },
  {
    label: "Userinfo + IP Literal",
    url: "http://paypal.com@192.168.1.50:8080/login/verify?session=98a7bc65de",
  },
  {
    label: "Punycode Hostname",
    url: "https://xn--80ak6aa92e.com/signin",
  },
];
