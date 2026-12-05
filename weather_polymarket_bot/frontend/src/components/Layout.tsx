import { NavLink, Outlet } from 'react-router-dom';

const links = [
  { to: '/', label: 'Overview' },
  { to: '/trust', label: 'Trust Dashboard' },
  { to: '/markets', label: 'Markets' },
  { to: '/performance', label: 'Performance' },
];

export default function Layout() {
  return (
    <div className="min-h-screen flex">
      <nav className="w-56 border-r border-border bg-surface-elevated flex flex-col py-6 px-4 shrink-0">
        <div className="mb-8">
          <h1 className="text-sm font-semibold tracking-wider text-text-muted uppercase">WPB</h1>
          <p className="text-xs text-text-muted mt-0.5">Weather Polymarket Bot</p>
        </div>
        <ul className="space-y-1 flex-1">
          {links.map((link) => (
            <li key={link.to}>
              <NavLink
                to={link.to}
                end={link.to === '/'}
                className={({ isActive }) =>
                  `block px-3 py-2 rounded-md text-sm transition-colors ${
                    isActive
                      ? 'bg-accent/10 text-accent-hover font-medium'
                      : 'text-text-secondary hover:text-text-primary hover:bg-surface-hover'
                  }`
                }
              >
                {link.label}
              </NavLink>
            </li>
          ))}
        </ul>
        <div className="text-xs text-text-muted pt-4 border-t border-border">
          Port 5174
        </div>
      </nav>
      <main className="flex-1 overflow-auto">
        <div className="max-w-6xl mx-auto p-6">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
