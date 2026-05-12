module.exports = {
  content: [
    "./src/**/*.{js,jsx,ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        olive: {
          50: '#f6f9f2',
          100: '#e8f3dc',
          200: '#d3e8b8',
          300: '#b8d887',
          400: '#95c256',
          500: '#7ba639',
          600: '#658c2f',
          700: '#537429',
          800: '#455e24',
          900: '#3c4f1f',
        },
      },
      fontFamily: {
        'arabic': ['Noto Sans Arabic', 'sans-serif'],
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
      },
    },
  },
  plugins: [],
}
