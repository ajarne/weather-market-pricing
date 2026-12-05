export default function ErrorBox({ message }: { message: string }) {
  return (
    <div className="border border-red/30 bg-red/5 rounded-lg px-4 py-3 text-sm text-red">
      {message}
    </div>
  );
}
