/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        primary: '#6C47FF',
        'primary-hover': '#5538DD',
        'bg-main': '#F8F7FF',
        'bg-card': '#FFFFFF',
        border: '#E2E0F0',
        'text-primary': '#1A1A2E',
        'text-secondary': '#6B6B8A',
        success: '#22C55E',
        warning: '#F59E0B',
        error: '#EF4444',
      },
      fontFamily: {
        sans: ['Inter', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
