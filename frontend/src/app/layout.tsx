import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import './globals.css';
import { Toaster } from 'react-hot-toast';

const inter = Inter({ subsets: ['latin'], display: 'swap' });

export const metadata: Metadata = {
  title: 'NEUROSCAN — Research Radiology Workstation',
  description:
    'Non-clinical research workstation for 3-Zone Conformal Risk Control MRI segmentation, UP-Radiomics stability filtering, and selective abstention.',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark" suppressHydrationWarning>
      <body
        className={`${inter.className} bg-[#0B0E14] text-[#E2E8F0] min-h-screen overflow-x-hidden selection:bg-sky-500/25`}
        suppressHydrationWarning
      >
        {children}
        <Toaster
          position="bottom-right"
          toastOptions={{
            style: {
              background: '#12161F',
              color: '#E2E8F0',
              border: '1px solid #1E2633',
              fontSize: '12px',
              borderRadius: '4px',
            },
          }}
        />
      </body>
    </html>
  );
}
