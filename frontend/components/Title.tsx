"use client";
import DecryptedText from "@/components/reactbits/DecryptedText";

/** Page heading that decodes itself once, then stays put. */
export default function Title({ text }: { text: string }) {
  return (
    <h1>
      <DecryptedText key={text} text={text} animateOn="view" sequential speed={12} useOriginalCharsOnly encryptedClassName="cipher" />
    </h1>
  );
}
